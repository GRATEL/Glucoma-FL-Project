import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix
from preprocessing import RimOneDataset, base_transform

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, 2)
model.load_state_dict(torch.load("models/resnet18_pooled.pth", map_location=device))
model = model.to(device)
model.eval()

# Both subsets of one partition together are all 485 images
dataset = RimOneDataset("data/raw/RIM-ONE_DL/partitioned_randomly",
                        ["training_set", "test_set"], base_transform)
loader = DataLoader(dataset, batch_size=16, shuffle=False)

labels_all, probs_all = [], []
with torch.no_grad():
    for images, labels in loader:
        outputs = model(images.to(device))
        probs_all.extend(torch.softmax(outputs, dim=1)[:, 1].cpu().tolist())
        labels_all.extend(labels.tolist())

y_true = np.array(labels_all)
y_prob = np.array(probs_all)
y_pred = (y_prob >= 0.5).astype(int)
tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
fpr, tpr, _ = roc_curve(y_true, y_prob)

print(f"RIM-ONE DL images: {len(y_true)} | glaucoma: {int(y_true.sum())}")
print(f"ROC-AUC: {roc_auc_score(y_true, y_prob):.4f}")
for spec in (0.85, 0.90):
    print(f"Sensitivity at specificity >= {spec:.2f}: {tpr[fpr <= 1 - spec].max():.4f}")
print(f"At 0.5 cutoff -> TP {tp} FN {fn} TN {tn} FP {fp}")
print(f"Sensitivity {tp / (tp + fn):.4f} | Specificity {tn / (tn + fp):.4f}")