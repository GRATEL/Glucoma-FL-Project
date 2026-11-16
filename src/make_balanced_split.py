"""Build the balanced control split.

Takes the same 640 training images that hospital_split.csv gives to the three
hospitals and deals them out again so that every hospital gets about the same
number of images, the same glaucoma share and the same mix of sources.
Only the arrangement changes, not the images, so any difference in results
between this split and the original one comes from how uneven the hospitals are.

Run from the project root:  python src/make_balanced_split.py
Reads:   data/processed/hospital_split.csv
Writes:  data/processed/hospital_split_balanced.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
HOSPITALS = ["A", "B", "C"]

ROOT = Path(__file__).resolve().parents[1]
src_path = ROOT / "data" / "processed" / "hospital_split.csv"
out_path = ROOT / "data" / "processed" / "hospital_split_balanced.csv"

df = pd.read_csv(src_path)
rng = np.random.default_rng(SEED)

# Deal each (source, label) group out to the hospitals in turn. One running
# counter is carried across groups so the hospital sizes also come out even.
parts = []
counter = 0
for _, group in df.groupby(["source", "label"], sort=True):
    group = group.sample(frac=1.0, random_state=int(rng.integers(0, 1_000_000)))
    group = group.copy()
    group["hospital"] = [HOSPITALS[(counter + i) % 3] for i in range(len(group))]
    counter += len(group)
    parts.append(group)

balanced = pd.concat(parts).sort_values(["hospital", "source", "label"]).reset_index(drop=True)

# Safety checks: same images, same labels, nothing lost or duplicated
assert len(balanced) == len(df)
assert balanced["path"].is_unique
assert set(balanced["path"]) == set(df["path"])
orig_label = df.set_index("path")["label"]
assert (balanced.set_index("path")["label"] == orig_label.loc[balanced["path"]].values).all()

balanced.to_csv(out_path, index=False)

print(f"Wrote {out_path}")
print()
print(f"{'Hospital':<10}{'Images':>8}{'Glaucoma':>10}{'Share':>8}{'From REFUGE':>14}{'From RIM-ONE DL':>17}")
for h in HOSPITALS:
    d = balanced[balanced["hospital"] == h]
    n, g = len(d), int(d["label"].sum())
    refuge = int(d["source"].str.lower().str.startswith("refuge").sum())
    print(f"{h:<10}{n:>8}{g:>10}{g / n:>8.1%}{refuge:>14}{n - refuge:>17}")
print(f"{'All':<10}{len(balanced):>8}{int(balanced['label'].sum()):>10}{balanced['label'].mean():>8.1%}")