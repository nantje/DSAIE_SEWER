"""Build a multi-label CSV from indexed segmentation masks.

Mask encoding: single-channel PNG, 0 = background, pixel values 1..8 = classes.
A class is labelled 1 if any pixel in the mask has that value, otherwise 0.

    1: BAB crack            5: BBB attached deposit
    2: BAC fracture         6: BBC settled deposit
    3: BAJ displaced joint  7: BBE obstacle
    4: BBA root             8: BDD water level

From a notebook (paths are resolved from the notebook's working directory):
    from make_multilabel_csv import build_multilabel_csv
    df = build_multilabel_csv("../data/UK_data/images",
                              "../data/UK_data/masks",
                              "../data/preprocessed data/multilabel.csv")

From a terminal:
    python make_multilabel_csv.py --image_dir ... --mask_dir ... --out ...
"""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

CLASS_NAMES = ["BAB", "BAC", "BAJ", "BBA", "BBB", "BBC", "BBE", "BDD"]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def build_multilabel_csv(image_dir, mask_dir, out_csv, mask_suffix="_mask",
                         class_names=CLASS_NAMES, verbose=True):
    """Scan image_dir, look up each image's mask in mask_dir, save and return the CSV as a DataFrame."""
    image_dir, mask_dir, out_csv = Path(image_dir), Path(mask_dir), Path(out_csv)
    num_classes = len(class_names)

    for d in (image_dir, mask_dir):
        if not d.exists():
            raise FileNotFoundError(
                f"{d.resolve()} does not exist (current working dir: {Path.cwd()})")

    # Index all masks once: image name -> list of mask paths
    mask_index = defaultdict(list)
    for mp in mask_dir.rglob(f"*{mask_suffix}.png"):
        mask_index[mp.stem[: -len(mask_suffix)]].append(mp)

    rows, no_mask, duplicates, bad_values = [], [], [], []

    for img_path in sorted(image_dir.rglob("*")):
        if img_path.suffix.lower() not in IMG_EXTS or img_path.stem.endswith(mask_suffix):
            continue

        name = img_path.stem
        rel = img_path.relative_to(image_dir)
        folder = rel.parent.as_posix() if rel.parent != Path(".") else ""

        labels = np.zeros(num_classes, dtype=int)
        candidates = mask_index.get(name, [])

        # If several masks share the same name, prefer the one in the same subfolder
        if len(candidates) > 1:
            same_folder = [m for m in candidates if folder and folder in m.as_posix()]
            duplicates.append(name)
            candidates = same_folder or candidates

        if candidates:
            mask = np.array(Image.open(candidates[0]))
            if mask.ndim == 3:
                mask = mask[..., 0]
            present = set(np.unique(mask).tolist())
            if present - set(range(num_classes + 1)):
                bad_values.append((candidates[0].name, sorted(present)))
            for cid in range(1, num_classes + 1):  # 0 = background
                labels[cid - 1] = int(cid in present)
        else:
            no_mask.append(str(rel))

        rows.append({
            "image_name": name,
            "folder": folder,
            "image_rel_path": rel.as_posix(),
            **dict(zip(class_names, labels)),
        })

    if not rows:
        raise RuntimeError(
            f"No images found in {image_dir.resolve()} with extensions {IMG_EXTS}")

    df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)

    if verbose:
        print(f"Saved {len(df)} rows -> {out_csv.resolve()}")
        print(f"Images without a mask (all zeros): {len(no_mask)}")
        print(f"Image names matching multiple masks: {len(set(duplicates))}")
        print(f"Masks with unexpected pixel values: {len(bad_values)}")
        print("\nImages per folder:")
        print(df["folder"].value_counts().to_string())
        print("\nImages per class:")
        print(df[class_names].sum().to_string())
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image_dir", type=Path, required=True)
    ap.add_argument("--mask_dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("multilabel.csv"))
    ap.add_argument("--suffix", default="_mask")
    args = ap.parse_args()
    build_multilabel_csv(args.image_dir, args.mask_dir, args.out, args.suffix)


if __name__ == "__main__":
    main()