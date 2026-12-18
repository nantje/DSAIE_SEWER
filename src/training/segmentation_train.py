"""Train a U-Net on data/UK_data.

Writes to src/evaluation/results/:
    best_unet.pt    weights of the epoch with the best validation defect mIoU
    train_log.txt   one line per epoch (also printed), read by plot_training_curve()
                    in segmentation_visualize.py; overwritten on every new run

Run from any folder (paths are resolved from the repo root):
    python src/training/segmentation_train.py
"""
import sys
import time
from pathlib import Path

import albumentations as A
import segmentation_models_pytorch as smp
import torch
from albumentations.pytorch import ToTensorV2
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

REPO = Path(__file__).resolve().parents[2]  # DSAIE_SEWER/
sys.path.insert(0, str(REPO))
from src.segmentation_load_data import CLASSES, NUM_CLASSES, SewerDataset, list_samples  # noqa: E402

ROOT = REPO / "data" / "UK_data"
OUT = REPO / "src" / "evaluation" / "results"
EPOCHS, BS = 60, 4  # BS=4 fits a 4 GB GPU; try 8 if memory allows
H, W = 384, 512  # frames are ~492x369 with varying widths; both sides must be divisible by 32


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    # Split 70/15/15, stratified by folder so every defect class appears in each split
    samples = list_samples(ROOT)
    folders = [s[3] for s in samples]
    train_s, rest = train_test_split(samples, test_size=0.30, stratify=folders, random_state=42)
    val_s, test_s = train_test_split(rest, test_size=0.50, stratify=[s[3] for s in rest], random_state=42)

    train_tf = A.Compose([
        A.Resize(H, W),
        A.HorizontalFlip(p=0.5),
        A.Rotate(limit=15, border_mode=0, p=0.5),
        A.RandomBrightnessContrast(0.3, 0.3, p=0.7),
        A.CLAHE(p=0.3),
        A.OneOf([A.MotionBlur(), A.GaussianBlur(), A.ImageCompression()], p=0.4),
        A.Normalize(), ToTensorV2(),
    ])
    eval_tf = A.Compose([A.Resize(H, W), A.Normalize(), ToTensorV2()])

    train_loader = DataLoader(SewerDataset(train_s, train_tf), BS, shuffle=True, num_workers=4,
                              drop_last=True, persistent_workers=True)
    val_loader = DataLoader(SewerDataset(val_s, eval_tf), BS, num_workers=4, persistent_workers=True)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = smp.Unet("efficientnet-b3", encoder_weights="imagenet", in_channels=3, classes=NUM_CLASSES).to(dev)
    dice = smp.losses.DiceLoss("multiclass")
    focal = smp.losses.FocalLoss("multiclass")
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-4, total_steps=EPOCHS * len(train_loader))
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")

    log = open(OUT / "train_log.txt", "w", encoding="utf-8")

    def report(line):
        """Print a line and append it to train_log.txt (flushed, so the log survives a crash)."""
        print(line)
        log.write(line + "\n"); log.flush()

    report(f"device {dev}  epochs {EPOCHS}  batch {BS}  size {H}x{W}  "
           f"train/val/test {len(train_s)}/{len(val_s)}/{len(test_s)}")

    best = 0.0
    for epoch in range(EPOCHS):
        t0 = time.time()
        model.train()
        for img, mask in train_loader:
            img, mask = img.to(dev), mask.to(dev)
            with torch.autocast(dev, enabled=dev == "cuda"):
                logits = model(img)
                loss = dice(logits, mask) + focal(logits, mask)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()

        model.eval(); tp = fp = fn = 0
        with torch.no_grad():
            for img, mask in val_loader:
                pred = model(img.to(dev)).argmax(1)
                s = smp.metrics.get_stats(pred, mask.to(dev), mode="multiclass", num_classes=NUM_CLASSES)
                tp, fp, fn = tp + s[0].sum(0), fp + s[1].sum(0), fn + s[2].sum(0)
        iou = (tp / (tp + fp + fn).clamp(min=1)).tolist()
        miou = sum(iou[1:]) / (NUM_CLASSES - 1)  # mean over defect classes, background excluded
        # Keep this format: plot_training_curve() in segmentation_visualize.py parses
        # "epoch N ... defect mIoU X" and "<class name>=X" from each line.
        report(f"epoch {epoch:3d}  {time.time() - t0:5.1f}s  loss {loss.item():.3f}  defect mIoU {miou:.3f}  " +
               "  ".join(f"{CLASSES[c][1]}={iou[c]:.2f}" for c in range(1, NUM_CLASSES)))
        if miou > best:
            best = miou
            torch.save(model.state_dict(), OUT / "best_unet.pt")

    report(f"best validation defect mIoU {best:.3f}  (weights in {OUT / 'best_unet.pt'})")
    log.close()


if __name__ == "__main__":
    main()
