from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image



def plot_random_image_class(
    df_preds: pd.DataFrame,
    base_dir: str | Path = ".",
    filename_col: str = "Filename",
    threshold: float = 0.5,
    seed: int | None = None,
):
  """Pick a random row and plot the image with all labels having probability > threshold."""
  class_cols = [col for col in df_preds.columns if col != filename_col]
  row = df_preds.sample(n=1, random_state=seed).iloc[0]

  # Filter all class probabilities strictly above the threshold
  scores = pd.to_numeric(row[class_cols], errors="coerce").dropna()
  active = [(cls, float(prob)) for cls, prob in scores.items() if prob > threshold]

  img_path = Path(base_dir) / str(row[filename_col])
  img = Image.open(img_path)

  if active:
    title = ", ".join(f"{cls} ({prob:.2f})" for cls, prob in active)
  else:
    title = f"No label > {threshold:.2f}"

  plt.figure(figsize=(6, 6))
  plt.imshow(img)
  plt.title(title)
  plt.axis("off")
  plt.tight_layout()
  plt.show()

  return {
      "filename": row[filename_col],
      "image_path": str(img_path),
      "active_labels": active,
  }



TARGET_CLASSES = [
    "attached deposit",
    "crack",
    "displaced joint",
    "fracture",
    "obstacle",
    "root",
    "settled deposit",
    "water level",
]

SEWERML_TO_8 = {
    "attached deposit": ["BE"],
    "crack": [],
    "displaced joint": ["FS"],
    "fracture": ["RB"],
    "obstacle": ["FO"],
    "root": ["RO"],
    "settled deposit": ["AF"],
    "water level": [],
}


def map_sewerml_to_8(
    df_preds: pd.DataFrame, filename_col: str = "Filename"
) -> pd.DataFrame:
  """Map Sewer-ML sigmoid probabilities to the 8 target classes keeping original scores."""
  out = pd.DataFrame(0.0, index=df_preds.index, columns=TARGET_CLASSES)

  for target_cls, src_cols in SEWERML_TO_8.items():
    # Use only mapped columns present in the input DataFrame
    valid_cols = [c for c in src_cols if c in df_preds.columns]
    if valid_cols:
      # Keep the highest probability among mapped Sewer-ML classes
      out[target_cls] = df_preds[valid_cols].max(axis=1)

  # Keep filename as a column and ensure unique rows per filename
  if filename_col in df_preds.columns:
    out.insert(0, filename_col, df_preds[filename_col])
    out = out.drop_duplicates(subset=[filename_col]).reset_index(drop=True)

  return out
