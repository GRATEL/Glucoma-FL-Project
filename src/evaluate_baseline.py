import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from torchvision import models
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, roc_curve,
                             confusion_matrix, ConfusionMatrixDisplay)
from preprocessing import RefugeDataset, base_transform

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# Rebuild the same model shape, then load the saved best weights
model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, 2)
model.load_state_dict(torch.load("models/resnet18_baseline_weighted.pth", map_location=device))
model = model.to(device)
model.eval()


def evaluate(split):
    dataset = RefugeDataset(f"data/raw/REFUGE/{split}", base_transform)
    loader = DataLoader(dataset, batch_size=16, shuffle=False)

    y_true, y_pred, y_prob = [], [], []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)[:, 1]  # probability of glaucoma
            preds = torch.argmax(outputs, dim=1)
            y_true.extend(labels.tolist())
            y_pred.extend(preds.cpu().tolist())
            y_prob.extend(probs.cpu().tolist())

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    print(f"\n=== {split.upper()} SET ({len(y_true)} images) ===")
    print(f"Glaucoma images: {sum(y_true)} | Normal images: {len(y_true) - sum(y_true)}")
    print(f"Accuracy:    {accuracy_score(y_true, y_pred):.4f}")
    print(f"Sensitivity: {recall_score(y_true, y_pred, zero_division=0):.4f}  (glaucoma cases caught)")
    print(f"Specificity: {tn / (tn + fp):.4f}  (normal eyes correctly cleared)")
    print(f"Precision:   {precision_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"F1-score:    {f1_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"ROC-AUC:     {roc_auc_score(y_true, y_prob):.4f}")

    # Sensitivity at a fixed specificity, independent of the 0.5 cutoff
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    for target_spec in (0.85, 0.90):
        ok = fpr <= (1 - target_spec)
        print(f"Sensitivity at specificity >= {target_spec:.2f}: {tpr[ok].max():.4f}")

    print(f"Confusion matrix -> TN: {tn}  FP: {fp}  FN: {fn}  TP: {tp}")

    disp = ConfusionMatrixDisplay(confusion_matrix(y_true, y_pred, labels=[0, 1]),
                                  display_labels=["Normal", "Glaucoma"])
    disp.plot(cmap="Blues")
    plt.title(f"Baseline confusion matrix ({split})")
    plt.savefig(f"results/confusion_matrix_{split}.png", dpi=150, bbox_inches="tight")
    plt.close()


evaluate("val")