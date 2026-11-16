import json
import os
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42

rows = []
for src in ["train", "val"]:
    split_dir = f"data/raw/REFUGE/{src}"
    with open(os.path.join(split_dir, "index.json")) as f:
        index = json.load(f)
    for entry in index.values():
        rows.append({
            "path": f"{split_dir}/Images_Cropped/{entry['ImgName']}",
            "label": entry["Label"],
            "source": f"refuge_{src}",
        })

df = pd.DataFrame(rows)
print("Pooled images:", len(df), "| glaucoma:", int(df["label"].sum()))

# Stratify on label + source so every piece keeps the same glaucoma share and camera mix
df["strata"] = df["label"].astype(str) + "_" + df["source"]

train_val_df, test_df = train_test_split(
    df, test_size=0.20, stratify=df["strata"], random_state=SEED)
train_df, val_df = train_test_split(
    train_val_df, test_size=0.25, stratify=train_val_df["strata"], random_state=SEED)

manifest = pd.concat([
    train_df.assign(split="train"),
    val_df.assign(split="val"),
    test_df.assign(split="test"),
]).drop(columns="strata").reset_index(drop=True)

os.makedirs("data/processed", exist_ok=True)
manifest.to_csv("data/processed/refuge_pooled_split.csv", index=False)

print("\nImages per split / source / label (0 = normal, 1 = glaucoma):")
print(manifest.groupby(["split", "source", "label"]).size().unstack(fill_value=0))