import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix
from preprocessing import ManifestDataset, train_transform, base_transform

MANIFEST = "data/processed/refuge_pooled_split.csv"
CHECKPOINT = "models/resnet18_pooled.pth"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# 1. Data
train_dataset = ManifestDataset(MANIFEST, "train", train_transform)
val_dataset = ManifestDataset(MANIFEST, "val", base_transform)
test_dataset = ManifestDataset(MANIFEST, "test", base_transform)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
print("Images -> train:", len(train_dataset), "| val:", len(val_dataset),
      "| test:", len(test_dataset))

# 2. Model (same setup as before)
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
for param in model.parameters():
    param.requires_grad = False
for param in model.layer4.parameters():
    param.requires_grad = True
model.fc = nn.Linear(model.fc.in_features, 2)
model = model.to(device)

class_weights = torch.tensor([1.0, 9.0]).to(device)
criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = torch.optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()), lr=0.0001)


def predict(loader):
    model.eval()
    labels_all, probs_all = [], []
    with torch.no_grad():
        for images, labels in loader:
            outputs = model(images.to(device))
            probs_all.extend(torch.softmax(outputs, dim=1)[:, 1].cpu().tolist())
            labels_all.extend(labels.tolist())
    return np.array(labels_all), np.array(probs_all)


def report(name, y_true, y_prob):
    y_pred = (y_prob >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    se90 = tpr[fpr <= 0.10].max()
    print(f"{name}: AUC {roc_auc_score(y_true, y_prob):.4f} | "
          f"Sensitivity at specificity 0.90: {se90:.4f} | "
          f"at 0.5 cutoff: TP {tp} FN {fn} TN {tn} FP {fp}")


# 3. Training loop
num_epochs = 15
best_val_auc = 0.0

for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    y_val, p_val = predict(val_loader)
    val_auc = roc_auc_score(y_val, p_val)
    print(f"Epoch {epoch+1}/{num_epochs} | "
          f"Train Loss: {running_loss / len(train_loader):.4f} | Val AUC: {val_auc:.4f}")

    if val_auc > best_val_auc:
        best_val_auc = val_auc
        torch.save(model.state_dict(), CHECKPOINT)
        print("  → New best model saved")

# 4. Final test with the best checkpoint
model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
y_test, p_test = predict(test_loader)

print("\n=== POOLED TEST SET ===")
report("All test images", y_test, p_test)

sources = test_dataset.df["source"].values
for src in ["refuge_train", "refuge_val"]:
    mask = sources == src
    report(f"  {src}", y_test[mask], p_test[mask])
    