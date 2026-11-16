import os
from statistics import median
from PIL import Image

EXTS = (".png", ".jpg", ".jpeg")

def summarize(root):
    for dirpath, _, files in os.walk(root):
        imgs = [f for f in files if f.lower().endswith(EXTS)]
        if not imgs:
            continue
        widths, heights = [], []
        for f in imgs:
            with Image.open(os.path.join(dirpath, f)) as im:
                w, h = im.size
            widths.append(w)
            heights.append(h)
        print(dirpath)
        print(f"   {len(imgs)} images | width {min(widths)}-{max(widths)} "
              f"(median {median(widths):.0f}) | height {min(heights)}-{max(heights)} "
              f"(median {median(heights):.0f})")

print("=== RIM-ONE DL ===")
summarize("data/raw/RIM-ONE_DL")

print("\n=== REFUGE (Images_Cropped) ===")
for split in ["train", "val", "test"]:
    summarize(f"data/raw/REFUGE/{split}/Images_Cropped")