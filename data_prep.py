from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image


def load_metadata(csv_path: str | Path, col: str = "image_path") -> pd.DataFrame:
    """Load metadata CSV and clean column names."""
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin1"):
        try:
            df = pd.read_csv(csv_path, encoding=enc)
            break
        except UnicodeDecodeError:
            continue
    df.columns = df.columns.str.strip()
    if col not in df.columns:
        raise KeyError(f"Column '{col}' not found in {list(df.columns)}")
    return df


def sample_paths(df: pd.DataFrame, n: int = 55, seed: int = 42, col: str = "image_path") -> pd.DataFrame:
    """Sample n paths and normalize slashes."""
    paths = df[col].sample(n=min(n, len(df)), random_state=seed).astype(str).str.strip()
    return pd.DataFrame({"Filename": paths.str.replace("\\", "/", regex=False)})


def check_files(df_files: pd.DataFrame, data_root: str | Path) -> list[str]:
    """Return existing full file paths under data_root."""
    root = Path(data_root)
    existing = [str(root / p) for p in df_files["Filename"] if (root / p).exists()]
    print(f"Found {len(existing)}/{len(df_files)} files.")
    return existing


def show_image(img_path: str | Path, show: bool = True) -> tuple[int, int, str]:
    """Inspect image size and mode, optionally plotting it."""
    with Image.open(img_path) as im:
        w, h = im.size
        mode = im.mode
        if show:
            plt.figure(figsize=(6, 6))
            plt.imshow(im)
            plt.axis("off")
            plt.title(f"{Path(img_path).name} ({w}x{h}, {mode})")
            plt.show()
    return w, h, mode

def save_paths(df_files: pd.DataFrame, out_csv: str | Path) -> Path:
    """Save sampled filenames DataFrame to a CSV file."""
    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_files.to_csv(out_path, index=False, encoding="utf-8")
    return out_path