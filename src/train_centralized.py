import argparse
import csv
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=3)
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

ROOT = Path(__file__).resolve().parents[1]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)

_norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
base_transform = transforms.Compose(
    [transforms.Resize((224, 224)), transforms.ToTensor(), _norm])
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.1, contrast=0.1),
    transforms.ToTensor(),
    _norm,
])


class ImageListDataset(Dataset):
    def __init__(self, paths, labels, transform):
        self.paths, self.labels, self.transform = list(paths), list(labels), transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.transform(img), int(self.labels[i])


# Training data: all three hospitals pooled (the same 640 images the federated run uses)
hosp = pd.read_csv(ROOT / "data" / "processed" / "hospital_split.csv")
train_ds = ImageListDataset([str(ROOT / p) for p in hosp["path"]], hosp["label"], train_transform)
gen = torch.Generator().manual_seed(args.seed)
train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, generator=gen)

# Held-out tests: same two as the federated runs
ref = pd.read_csv(ROOT / "data" / "processed" / "refuge_pooled_split.csv")
ref = ref[ref["split"] == "test"]
refuge_loader = DataLoader(
    ImageListDataset([str(ROOT / p) for p in ref["path"]], ref["label"], base_transform),
    batch_size=32)

rim_dir = ROOT / "data" / "raw" / "RIM-ONE_DL" / "partitioned_by_hospital" / "test_set"
rp, rl = [], []
for cls, lab in (("normal", 0), ("glaucoma", 1)):
    for f in sorted((rim_dir / cls).iterdir()):
        if f.suffix.lower() in (".png", ".jpg", ".jpeg"):
            rp.append(str(f))
            rl.append(lab)
rimone_loader = DataLoader(ImageListDataset(rp, rl, base_transform), batch_size=32)
print("Train images:", len(train_ds), "| REFUGE test:", len(ref), "| RIM-ONE DL test:", len(rp))

# Model: same setup as the federated clients
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
for p in model.parameters():
    p.requires_grad = False
for p in model.layer4.parameters():
    p.requires_grad = True
model.fc = nn.Linear(model.fc.in_features, 2)
model = model.to(device)
params = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.Adam(params, lr=0.0001)
criterion = nn.CrossEntropyLoss()


def scores(loader):
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for images, labels in loader:
            out = model(images.to(device))
            ps.extend(torch.softmax(out, dim=1)[:, 1].cpu().tolist())
            ys.extend(labels.tolist())
    ys, ps = np.array(ys), np.array(ps)
    fpr, tpr, _ = roc_curve(ys, ps)
    return float(roc_auc_score(ys, ps)), float(tpr[fpr <= 0.10].max())


out_path = ROOT / "results" / f"centralized_seed{args.seed}.csv"
out_path.parent.mkdir(exist_ok=True)
with open(out_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["epoch", "refuge_auc", "refuge_se90", "rimone_auc", "rimone_se90"])

    def log(epoch):
        ra, rs = scores(refuge_loader)
        ma, ms = scores(rimone_loader)
        writer.writerow([epoch, ra, rs, ma, ms])
        f.flush()
        print(f"Epoch {epoch}: REFUGE AUC {ra:.4f} se90 {rs:.4f} | "
              f"RIM-ONE DL AUC {ma:.4f} se90 {ms:.4f}")

    log(0)
    for epoch in range(1, args.epochs + 1):
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            criterion(model(images), labels).backward()
            optimizer.step()
        log(epoch)

print("Saved:", out_path)