"""Laadt de sewer-dataset vanaf de lokale ./data map (gevuld vanuit OneDrive, nooit in git)."""
import os, warnings
from pathlib import Path
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parent.parent          # repo-root
DATA = Path(os.environ.get("SEWER_DATA_ROOT", ROOT / "data"))  # data/ in repo, of eigen pad
IMG_EXTS = {".jpg", ".jpeg", ".png"}

def _index_images(folder, exclude=()):
    """filename -> path voor alle afbeeldingen in folder (masks eruit)."""
    idx = {}
    for p in sorted(Path(folder).rglob("*")):
        if p.is_file() and p.suffix.lower() in IMG_EXTS and not any(t in p.name.lower() for t in exclude):
            idx[p.name] = p
    return idx

def _find_cols(df):
    """vind automatisch de filename- en label-kolom in een metadata-csv."""
    fn = next(c for c in df.columns
              if df[c].astype(str).str.lower().str.endswith(tuple(IMG_EXTS)).mean() > 0.5)
    lbl = next(c for c in df.columns if c != fn
               and any(h in c.lower() for h in ("label", "class", "code", "defect")))
    return fn, lbl

class _BaseCsvDataset(Dataset):
    folder = ""        # submap onder data/
    csv_hint = ""      # deel van de csv-naam
    csv_exclude = ""   # dit mag NIET in de csv-naam zitten
    mask_tokens = ()   # bestanden hiermee in de naam zijn masks

    def __init__(self, transform=None, root=None):
        root = Path(root) if root else DATA
        csvs = list(root.glob("*.csv"))
        if self.csv_exclude:
            csvs = [p for p in csvs if self.csv_exclude not in p.name.lower()] or csvs
        if self.csv_hint:
            hinted = [p for p in csvs if self.csv_hint in p.name.lower()]
            csvs = hinted or csvs
        self.csv_path = csvs[0]
        df = pd.read_csv(self.csv_path)
        fn, lbl = _find_cols(df)
        folder = root / self.folder
        if (folder / "Data").is_dir():
            folder = folder / "Data"     # Ofwat: Data/<code>/*.jpg
        idx = _index_images(folder, self.mask_tokens)
        df["_path"] = df[fn].astype(str).map(idx)
        n_missing = int(df["_path"].isna().sum())
        if n_missing:
            warnings.warn(f"{type(self).__name__}: {n_missing} csv-rijen zonder afbeelding")
        self.df = df.dropna(subset=["_path"]).reset_index(drop=True)
        self.label_col = lbl
        self.classes = sorted(self.df[lbl].astype(str).unique())
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = Image.open(r["_path"]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, self.class_to_idx[str(r[self.label_col])]   # (input, target)

class OfwatDataset(_BaseCsvDataset):
    folder = "Data-Ofwat_full"
    csv_hint = "ofwat"

class UKDataset(_BaseCsvDataset):
    folder = "UK_data"
    csv_hint = "uk"
    csv_exclude = "ofwat"
    mask_tokens = ("_mask", "-mask", "mask")   # masks worden NIET als input gebruikt