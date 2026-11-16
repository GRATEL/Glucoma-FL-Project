import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models
from sklearn.metrics import roc_auc_score
from preprocessing import RefugeDataset, train_transform, base_transform

# 1. Set up device (CPU in our case)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# 2. Load datasets
train_dataset = RefugeDataset("data/raw/REFUGE/train", train_transform)
val_dataset = RefugeDataset("data/raw/REFUGE/val", base_transform)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

# 3. Load pretrained ResNet-18
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

# 4. Freeze all layers except the final block and classifier
for param in model.parameters():
    param.requires_grad = False

for param in model.layer4.parameters():
    param.requires_grad = True

# 5. Replace the final classification layer (1000 classes -> 2 classes)
model.fc = nn.Linear(model.fc.in_features, 2)
model = model.to(device)

# 6. Loss function and optimizer
# Normal outnumbers glaucoma 9 to 1, so a glaucoma mistake counts 9 times more
class_weights = torch.tensor([1.0, 9.0]).to(device)
criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = torch.optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=0.0001
)

# 7. Training loop
num_epochs = 15
best_val_auc = 0.0

for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    train_acc = 100 * correct / total
    avg_loss = running_loss / len(train_loader)

    # Validation (also collect glaucoma probabilities to compute AUC)
    model.eval()
    val_correct = 0
    val_total = 0
    all_labels, all_probs = [], []
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            val_total += labels.size(0)
            val_correct += (predicted == labels).sum().item()
            all_labels.extend(labels.cpu().tolist())
            all_probs.extend(torch.softmax(outputs, dim=1)[:, 1].cpu().tolist())

    val_acc = 100 * val_correct / val_total
    val_auc = roc_auc_score(all_labels, all_probs)

    if val_auc > best_val_auc:
        best_val_auc = val_auc
        torch.save(model.state_dict(), "models/resnet18_baseline_weighted.pth")
        print(f"  → New best model saved (Val AUC: {val_auc:.4f})")

    print(f"Epoch {epoch+1}/{num_epochs} | "
          f"Train Loss: {avg_loss:.4f} | Train Acc: {train_acc:.2f}% | "
          f"Val Acc: {val_acc:.2f}% | Val AUC: {val_auc:.4f}")

print(f"\nTraining complete. Best validation AUC: {best_val_auc:.4f}")