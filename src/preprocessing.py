import json
import os
from PIL import Image
from torchvision import transforms
from torch.utils.data import Dataset

base_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.1, contrast=0.1),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

class RefugeDataset(Dataset):
    def __init__(self, split_dir, transform, image_subfolder="Images_Cropped"):
        index_path = os.path.join(split_dir, "index.json")
        with open(index_path, "r") as f:
            self.index = json.load(f)

        self.entries = list(self.index.values())
        self.image_dir = os.path.join(split_dir, image_subfolder)
        self.transform = transform

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        entry = self.entries[idx]
        img_path = os.path.join(self.image_dir, entry["ImgName"])
        img = Image.open(img_path).convert("RGB")
        img = self.transform(img)
        label = entry["Label"]
        return img, label
    
    
    
import pandas as pd


class ManifestDataset(Dataset):
    """Loads the images listed in the split CSV (columns: path, label, source, split)."""
    def __init__(self, manifest_path, split, transform):
        df = pd.read_csv(manifest_path)
        self.df = df[df["split"] == split].reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(row["path"]).convert("RGB")
        return self.transform(img), int(row["label"])
    
class RimOneDataset(Dataset):
    """RIM-ONE DL images from folders named glaucoma / normal.
    Labels use the REFUGE convention: 0 = normal, 1 = glaucoma."""
    LABELS = {"normal": 0, "glaucoma": 1}

    def __init__(self, partition_dir, subsets, transform):
        self.samples = []
        for subset in subsets:  # for example "training_set", "test_set"
            for cls, label in self.LABELS.items():
                folder = os.path.join(partition_dir, subset, cls)
                for name in sorted(os.listdir(folder)):
                    if name.lower().endswith((".png", ".jpg", ".jpeg")):
                        self.samples.append((os.path.join(folder, name), label))
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        return self.transform(img), label