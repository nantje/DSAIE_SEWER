"""Shared data loader for UK_data. Import it from a training script; no need to run it.

    from src.general_data_loader import get_dataloaders
    loaders = get_dataloaders(batch_size=4)
    for image, mask, labels in loaders["train"]: ...      # also "val" and "test"

image   (3, H, W) normalised RGB
mask    (H, W) class id per pixel, see CLASSES            -> segmentation
labels  (8,) 0/1 per defect, for classes 1 to 8           -> classification

The train/val/test sets are fixed in configs/uk_split.json, so all models can be compared.
Augmentation is off by default. With get_dataloaders(augment=True) the training images are randomly
augmented, differently in every epoch; val and test images never are.
"""
import json
from pathlib import Path

import albumentations as A
import cv2
import torch
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader, Dataset

REPO = Path(__file__).resolve().parents[1]  # DSAIE_SEWER/
ROOT = REPO / "data" / "UK_data"
SPLIT_FILE = REPO / "configs" / "uk_split.json"
H, W = 384, 512  # image size the models get

# Mask pixel value -> MSCC code / name
CLASSES = {
    0: ("-",   "background"),
    1: ("BAB", "crack"),
    2: ("BAC", "fracture"),
    3: ("BAJ", "displaced joint"),
    4: ("BBA", "root"),
    5: ("BBB", "attached deposit"),
    6: ("BBC", "settled deposit"),
    7: ("BBE", "obstacle"),
    8: ("BDD", "water level"),
}
NUM_CLASSES = len(CLASSES)

# Validation and test images, and training images without augmentation: the same every time
STANDARD = A.Compose([A.Resize(H, W), A.Normalize(), ToTensorV2()])

# Training images with augment=True: the random changes are drawn again every time an image is loaded, so every epoch differs
AUGMENTED = A.Compose([
    A.Resize(H, W),
    A.HorizontalFlip(p=0.5),
    A.Rotate(limit=15, border_mode=0, p=0.5),  # small angles only: water must stay at the bottom
    A.RandomBrightnessContrast(0.3, 0.3, p=0.7),
    A.CLAHE(p=0.3),
    A.OneOf([A.MotionBlur(), A.GaussianBlur(), A.ImageCompression()], p=0.4),
    A.Normalize(), ToTensorV2(),
])


def get_split(root=ROOT):
    """Return {"train"/"val"/"test": [(image path, json path, mask path, labels), ...]}."""
    split = json.loads(SPLIT_FILE.read_text())
    images = {p.stem: p for p in Path(root).glob("images/*/*.jpg")}
    if set(images) != {name for names in split.values() for name in names}:
        raise ValueError(f"The images in {root} do not match {SPLIT_FILE}; is UK_data complete?")

    def sample(name):
        json_path = images[name].with_suffix(".json")
        codes = {shape["label"] for shape in json.loads(json_path.read_text())["shapes"]}
        labels = [float(CLASSES[c][0] in codes) for c in range(1, NUM_CLASSES)]
        return str(images[name]), str(json_path), str(Path(root) / "masks" / f"{name}_mask.png"), labels

    return {part: [sample(name) for name in names] for part, names in split.items()}


class SewerDataset(Dataset):
    """One part of get_split(). The transform (albumentations) is applied to image and mask together."""

    def __init__(self, samples, transform):
        self.samples, self.transform = samples, transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        image_path, _, mask_path, labels = self.samples[i]
        image = cv2.cvtColor(cv2.imread(image_path), cv2.COLOR_BGR2RGB)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        out = self.transform(image=image, mask=mask)
        return out["image"], out["mask"].long(), torch.tensor(labels)


def get_dataloaders(batch_size=4, augment=False):
    """Return {"train"/"val"/"test": DataLoader}. Only the training images are shuffled,
    and only they are augmented if augment=True."""
    split = get_split()
    options = dict(batch_size=batch_size, pin_memory=torch.cuda.is_available())
    return {
        "train": DataLoader(SewerDataset(split["train"], AUGMENTED if augment else STANDARD),
                            shuffle=True, drop_last=True, **options),
        "val": DataLoader(SewerDataset(split["val"], STANDARD), **options),
        "test": DataLoader(SewerDataset(split["test"], STANDARD), **options),
    }
