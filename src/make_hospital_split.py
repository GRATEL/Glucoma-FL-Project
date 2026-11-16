import os
import pandas as pd

SEED = 42

# (hospital, source, glaucoma images, normal images)
PLAN = [
    ("A", "refuge_train", 15, 185),
    ("A", "refuge_val",   15, 185),
    ("B", "refuge_train",  9,  15),
    ("B", "refuge_val",    9,  15),
    ("B", "rimone",       42,  30),
    ("C", "rimone",       74,  46),
]

# REFUGE training pool from the pooled split (480 images)
manifest = pd.read_csv("data/processed/refuge_pooled_split.csv")
refuge = manifest[manifest["split"] == "train"][["path", "label", "source"]]

# RIM-ONE DL by-hospital training set (311 images)
rim_root = "data/raw/RIM-ONE_DL/partitioned_by_hospital/training_set"
rim_rows = []
for cls, label in (("normal", 0), ("glaucoma", 1)):
    for name in sorted(os.listdir(os.path.join(rim_root, cls))):
        if name.lower().endswith((".png", ".jpg", ".jpeg")):
            rim_rows.append({"path": f"{rim_root}/{cls}/{name}",
                             "label": label, "source": "rimone"})
rim = pd.DataFrame(rim_rows)

pool = pd.concat([refuge, rim], ignore_index=True)
print("Training pool:", len(pool), "images | glaucoma:", int(pool["label"].sum()))

parts = []
for hospital, src, n_g, n_n in PLAN:
    for label, n in ((1, n_g), (0, n_n)):
        candidates = pool[(pool["source"] == src) & (pool["label"] == label)]
        if len(candidates) < n:
            raise ValueError(f"Not enough images: {src}, label {label}: "
                             f"need {n}, have {len(candidates)}")
        chosen = candidates.sample(n=n, random_state=SEED)
        pool = pool.drop(chosen.index)      # each image goes to one hospital only
        parts.append(chosen.assign(hospital=hospital))

hospitals = pd.concat(parts).reset_index(drop=True)
hospitals.to_csv("data/processed/hospital_split.csv", index=False)

print("\nImages per hospital / source / label (0 = normal, 1 = glaucoma):")
print(hospitals.groupby(["hospital", "source", "label"]).size().unstack(fill_value=0))

summary = hospitals.groupby("hospital")["label"].agg(images="count", glaucoma="sum")
summary["glaucoma_share"] = (summary["glaucoma"] / summary["images"]).round(3)
print("\nPer hospital:")
print(summary)
print("\nTotal:", len(hospitals), "images,", int(hospitals["label"].sum()), "glaucoma")
