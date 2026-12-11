"""Load the sewer CCTV datasets from ./data (never committed to git — see .gitignore).

Expected layout under <repo>/data/:
    Data/<code>/*.jpg                      Ofwat images (codes B, CC, ...)
    UK_data/images/<label>/*.jpg           UK images
    UK_data/masks/<image-stem>_mask.png   UK masks
    Ofwat Sewer CCTV Metadata.csv         Ofwat metadata (image_path like 'B/B_1.jpg')
    metadata.csv                          UK metadata

Usage:
    ofwat = OfwatDataset(transform=tf)   # -> (image, label)
    uk    = UKDataset(transform=tf)    # -> (image, mask, label)
"""
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("SEWER_DATA_ROOT", ROOT / "data"))
IMG_EXTS = {".jpg", ".jpeg", ".png"}
MASK_DIR_PARTS = ("masks", "mask", "labels")
MASK_TOKENS = ("_mask", "-mask", "mask_", "_seg")


def index_images(folder: Path) -> dict:
    """Map both basename AND relative path -> image file (masks excluded)."""
    index = {}
    for p in sorted(Path(folder).rglob("*")):
        if not p.is_file() or p.suffix.lower() not in IMG_EXTS:
            continue
        if any(part.lower() in MASK_DIR_PARTS for part in p.parts):
            continue
        if any(t in p.name.lower() for t in MASK_TOKENS):
            continue
        index[p.name] = p
        index[p.relative_to(folder).as_posix()] = p
    return index


def find_mask(img_path: Path, masks_dir: Path) -> Path:
    stem = img_path.stem
    for cand in (masks_dir / f"{stem}_mask.png",
                 masks_dir / f"{stem}_mask.jpg",
                 masks_dir / f"{stem}.png",
                 img_path.parent / f"{stem}_mask.png"):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"No mask found for {img_path.name} in {masks_dir}")


def detect_columns(df: pd.DataFrame, prefer_label=()):
    """Return (filename_column, label_column) of a metadata csv."""
    fn_col = next(c for c in df.columns
                  if df[c].astype(str).str.lower().str.endswith(tuple(IMG_EXTS)).mean() > 0.5)
    by_lower = {c.lower(): c for c in df.columns}
    lbl_col = next((by_lower[p.lower()] for p in prefer_label if p.lower() in by_lower), None)
    if lbl_col is None:
        for c in df.columns:
            if c == fn_col or c.lower().endswith("_count"):
                continue
            if any(h in c.lower() for h in ("label", "code", "folder", "defect", "class")):
                lbl_col = c
                break
    return fn_col, lbl_col


class CsvImageDataset(Dataset):
    dataset_folder = ""
    image_subdir = ""
    csv_hints = ()
    csv_exclude = ""
    prefer_label = ()
    load_mask = False
    masks_subdir = "masks"

    def __init__(self, transform=None, mask_size=None, root=None):
        root = Path(root) if root else DATA

        csvs = sorted(root.glob("*.csv"))
        if self.csv_exclude:
            csvs = [p for p in csvs if self.csv_exclude not in p.name.lower()] or csvs
        for hint in self.csv_hints:
            hit = [p for p in csvs if hint in p.name.lower()]
            if hit:
                csvs = hit
                break
        self.csv_path = csvs[0]

        df = pd.read_csv(self.csv_path, low_memory=False)   # fix: DtypeWarning
        fn_col, lbl_col = detect_columns(df, self.prefer_label)
        print(f"{type(self).__name__}: csv={self.csv_path.name!r}  "
              f"filename_col={fn_col!r}  label_col={lbl_col!r}")
        self.label_col = lbl_col

        base = root / self.dataset_folder
        img_root = base / self.image_subdir if (base / self.image_subdir).is_dir() else base
        self.images_root = img_root
        self.masks_dir = base / self.masks_subdir
        index = index_images(img_root)
        names = df[fn_col].astype(str)
        low = {k.lower(): v for k, v in index.items()}
        df["_path"] = names.map(lambda s: index.get(s)
                                or low.get(str(s).lower())
                                or low.get(Path(str(s)).name.lower()))
        n_missing = int(df["_path"].isna().sum())
        if n_missing:
            warnings.warn(f"{type(self).__name__}: {n_missing} csv rows without matching image, "
                          f"e.g. {names[df['_path'].isna()].head(3).tolist()}")
        self.df = df.dropna(subset=["_path"]).reset_index(drop=True)

        self.classes = sorted(self.df[lbl_col].astype(str).unique())
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.transform = transform
        self.mask_size = mask_size

    def __len__(self):
        return len(self.df)

    def _load_mask(self, img_path: Path) -> torch.Tensor:
        m = Image.open(find_mask(img_path, self.masks_dir))
        if m.mode != "L":
            m = m.convert("L")
        if self.mask_size:
            m = m.resize((self.mask_size[1], self.mask_size[0]), Image.NEAREST)
        return torch.from_numpy(np.array(m, copy=True)).long()  # fix: writable array

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = Image.open(row["_path"]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        target = self.class_to_idx[str(row[self.label_col])]
        if self.load_mask:
            return img, self._load_mask(row["_path"]), target
        return img, target


class OfwatDataset(CsvImageDataset):
    """Ofwat: data/Data/<code>/*.jpg + 'Ofwat Sewer CCTV Metadata.csv' -> (image, label)"""
    dataset_folder = "Data"
    csv_hints = ("ofwat",)
    prefer_label = ("label_1_code", "folder_code", "folder")


class UKDataset(CsvImageDataset):
    """UK: data/UK_data/images/<label>/*.jpg + masks + metadata.csv -> (image, mask, label)"""
    dataset_folder = "UK_data"
    image_subdir = "images"
    masks_subdir = "masks"
    csv_hints = ("metadata",)
    csv_exclude = "ofwat"
    prefer_label = ("folder", "label_1_code", "folder_code")
    load_mask = True
