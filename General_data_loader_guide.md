# Guide: `general_data_loader.py`

Loads `UK_data` with one fixed train/val/test split, so all models can be compared. You import it to your training py file; you don't run this data loader file by itself.

**Needs:** `data/UK_data/` and `configs/uk_split.json` (the split: 639 / 134 / 135 images).

The json split is created by make_uk_split.py. This file had only to be run once and doesnt need to be used anymore.

## Elements

| Element | What it does |
|---|---|
| uk_split.json | fixed data split found in configurations folder |
| `H, W` | Image size (height and width) the model gets: 384 × 512 |
| `CLASSES` | Class code names |
| `STANDARD` | Resize + normalise the images for input|
| `AUGMENTED` | `STANDARD` + random flip, rotation, contrast, blur; different every epoch |
| `get_split()` | Sets up file paths and labels per train/val/test set |
| `SewerDataset` | Loads one image with its mask and labels |
| **`get_dataloaders()`** | **Combines all of the above; normally the only function you need** |

## Options of `get_dataloaders()`

| Option | Default | Meaning |
|---|---|---|
| `batch_size` | 4 | Images per step; lower it if the GPU runs out of memory |
| `augment` | `False` | `True` augments the training images (never val/test) |

## What each batch contains

| | Shape | Use for |
|---|---|---|
| `image` | (batch, 3, 384, 512) | Model input |
| `mask` | (batch, 384, 512), values 0–8 | Segmentation: 9 model outputs (background included) |
| `labels` | (batch, 8), values 0/1 | Multi-label classification: 8 model outputs (background excluded) |

## Use it in a training file

Save the file in `src/training/`.

```python
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # so that "src" is found
from src.general_data_loader import NUM_CLASSES, get_dataloaders


def main():
    loaders = get_dataloaders(batch_size=4, augment=False)
    ...  # create your model with NUM_CLASSES outputs

    for epoch in range(60):
        for image, mask, labels in loaders["train"]:
            ...  # training step
        for image, mask, labels in loaders["val"]:
            ...  # validation step

```

## For a fair comparison

- Use the same `augment` setting for every model.
- Choose the best epoch with `val`; use `test` only for the final score.
- Don't change `configs/uk_split.json`.
