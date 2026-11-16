"""Glaucoma federated learning: model, data and training code."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

HOSPITALS = ["A", "B", "C"]  # partition-id 0, 1, 2

_norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
base_transform = transforms.Compose(
    [transforms.Resize((224, 224)), transforms.ToTensor(), _norm]
)
train_transform = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        _norm,
    ]
)


def build_model(pretrained: bool = False) -> nn.Module:
    """ResNet-18 where only layer4 and the new output layer are trainable."""
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    for param in model.parameters():
        param.requires_grad = False
    for param in model.layer4.parameters():
        param.requires_grad = True
    model.fc = nn.Linear(model.fc.in_features, 2)
    return model


class ImageListDataset(Dataset):
    def __init__(self, paths, labels, transform):
        self.paths = list(paths)
        self.labels = list(labels)
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.transform(img), int(self.labels[idx])


def load_hospital_data(partition_id: int, project_root: str, batch_size: int, balanced: bool = False):
    """Training images of one simulated hospital (0 = A, 1 = B, 2 = C)."""
    root = Path(project_root)
    split_file = "hospital_split_balanced.csv" if balanced else "hospital_split.csv"
    df = pd.read_csv(root / "data" / "processed" / split_file)
    df = df[df["hospital"] == HOSPITALS[partition_id]]
    paths = [str(root / p) for p in df["path"]]
    dataset = ImageListDataset(paths, df["label"], train_transform)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)


def load_test_sets(project_root: str, batch_size: int = 32):
    """Held-out tests: REFUGE test (pooled split) and RIM-ONE DL by-hospital test_set."""
    root = Path(project_root)

    df = pd.read_csv(root / "data" / "processed" / "refuge_pooled_split.csv")
    df = df[df["split"] == "test"]
    refuge = ImageListDataset(
        [str(root / p) for p in df["path"]], df["label"], base_transform
    )

    rim_dir = (
        root / "data" / "raw" / "RIM-ONE_DL" / "partitioned_by_hospital" / "test_set"
    )
    paths, labels = [], []
    for cls, label in (("normal", 0), ("glaucoma", 1)):
        for f in sorted((rim_dir / cls).iterdir()):
            if f.suffix.lower() in (".png", ".jpg", ".jpeg"):
                paths.append(str(f))
                labels.append(label)
    rimone = ImageListDataset(paths, labels, base_transform)

    return (
        DataLoader(refuge, batch_size=batch_size),
        DataLoader(rimone, batch_size=batch_size),
    )


def train(model, loader, epochs, lr, mu, device):
    """Local training. mu = 0 is plain FedAvg; mu > 0 adds the FedProx proximal term."""
    model.to(device)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    global_params = [p.detach().clone() for p in params]
    optimizer = torch.optim.Adam(params, lr=lr)
    criterion = nn.CrossEntropyLoss()

    running, steps = 0.0, 0
    for _ in range(epochs):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            if mu > 0:
                prox = sum(((p - g) ** 2).sum() for p, g in zip(params, global_params))
                loss = loss + (mu / 2) * prox
            loss.backward()
            optimizer.step()
            running += loss.item()
            steps += 1
    return running / max(steps, 1)


def predict_probs(model, loader, device):
    """Glaucoma probability for every image in the loader."""
    model.to(device)
    model.eval()
    labels_all, probs_all = [], []
    with torch.no_grad():
        for images, labels in loader:
            out = model(images.to(device))
            probs_all.extend(torch.softmax(out, dim=1)[:, 1].cpu().tolist())
            labels_all.extend(labels.tolist())
    return np.array(labels_all), np.array(probs_all)


def summarize(y_true, y_prob):
    """ROC-AUC and sensitivity at specificity >= 0.90."""
    auc = roc_auc_score(y_true, y_prob)
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    se90 = tpr[fpr <= 0.10].max()
    return float(auc), float(se90)