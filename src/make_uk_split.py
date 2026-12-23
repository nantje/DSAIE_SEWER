"""Creates configs/uk_split.json, the fixed train/val/test split of UK_data.

Already done; kept to show how the split was made. It never overwrites an existing split file,
because results on different splits cannot be compared.
"""
import json
from pathlib import Path

from sklearn.model_selection import train_test_split

REPO = Path(__file__).resolve().parents[1]  # DSAIE_SEWER/
ROOT = REPO / "data" / "UK_data"
SPLIT_FILE = REPO / "configs" / "uk_split.json"

# (Nearly) identical frames saved under two names. All of them go in train, otherwise val/test
# would contain images the model has already seen.
DUPLICATES = {"CC_8", "CL_60", "CC_434", "CL_518", "JDM_2", "JDM_247", "JDM_107", "JDM_310", "JDM_126", "JDM_316"}


def make_split():
    """70/15/15, stratified by image folder so every defect appears in each set."""
    images = sorted(ROOT.glob("images/*/*.jpg"), key=lambda p: (p.parent.name, p.name))
    folder = {p.stem: p.parent.name for p in images}
    train, rest = train_test_split(list(folder), test_size=0.30, random_state=42, stratify=list(folder.values()))
    val, test = train_test_split(rest, test_size=0.50, random_state=42, stratify=[folder[n] for n in rest])
    return {"train": sorted(set(train) | DUPLICATES),
            "val": sorted(set(val) - DUPLICATES),
            "test": sorted(set(test) - DUPLICATES)}


if __name__ == "__main__":
    if SPLIT_FILE.exists():
        print(f"{SPLIT_FILE} already exists; nothing changed")
    else:
        SPLIT_FILE.write_text(json.dumps(make_split(), indent=1) + "\n")
        print(f"wrote {SPLIT_FILE}")
