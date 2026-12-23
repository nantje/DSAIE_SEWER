"""Train a U-Net on UK_data, using the fixed split of src/general_data_loader.py.

    python src/training/uk_segmentation_train.py

Writes to src/evaluation/results/ (overwritten on every run):
    best_unet.pt    weights of the epoch with the best validation defect mIoU
    train_log.txt   one line per epoch, read by segmentation_visualize.py
"""
import sys
import time
from pathlib import Path

import segmentation_models_pytorch as smp
import torch

REPO = Path(__file__).resolve().parents[2]  # DSAIE_SEWER/
sys.path.insert(0, str(REPO))
from src.general_data_loader import CLASSES, NUM_CLASSES, get_dataloaders  # noqa: E402

OUT = REPO / "src" / "evaluation" / "results"
EPOCHS, BATCH_SIZE, LR = 60, 4, 3e-4  # batch size 4 fits a 4 GB GPU
AUGMENT = False  # True = random flips, rotations, brightness etc. on the training images
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
AMP = DEVICE == "cuda"  # mixed precision: faster and uses less GPU memory


def batches(loader):
    """Yield (image, mask) on the GPU; the classification labels are not used here."""
    for image, mask, _ in loader:
        yield image.to(DEVICE, non_blocking=True), mask.to(DEVICE, non_blocking=True)


@torch.no_grad()
def validate(model, loader):
    """Return the IoU per class over all validation pixels."""
    model.eval()
    confusion = torch.zeros(NUM_CLASSES ** 2, dtype=torch.long, device=DEVICE)
    for image, mask in batches(loader):
        with torch.autocast(DEVICE, enabled=AMP):
            pred = model(image).argmax(1)
        confusion += torch.bincount((mask * NUM_CLASSES + pred).flatten(), minlength=NUM_CLASSES ** 2)
    confusion = confusion.view(NUM_CLASSES, NUM_CLASSES)  # rows = true class, columns = predicted
    correct = confusion.diag()
    return (correct / (confusion.sum(0) + confusion.sum(1) - correct).clamp(min=1)).tolist()


def main():
    loaders = get_dataloaders(BATCH_SIZE, augment=AUGMENT)
    train, val = loaders["train"], loaders["val"]

    model = smp.Unet("efficientnet-b3", encoder_weights="imagenet", classes=NUM_CLASSES).to(DEVICE)
    dice, focal = smp.losses.DiceLoss("multiclass"), smp.losses.FocalLoss("multiclass")
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=LR, total_steps=EPOCHS * len(train))
    scaler = torch.amp.GradScaler(enabled=AMP)

    OUT.mkdir(parents=True, exist_ok=True)
    best = 0.0
    with open(OUT / "train_log.txt", "w", encoding="utf-8", buffering=1) as log:
        for epoch in range(EPOCHS):
            start, total_loss = time.time(), 0.0
            model.train()
            for image, mask in batches(train):
                with torch.autocast(DEVICE, enabled=AMP):
                    logits = model(image)
                    loss = dice(logits, mask) + focal(logits, mask)
                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                total_loss += loss.detach()

            iou = validate(model, val)
            miou = sum(iou[1:]) / (NUM_CLASSES - 1)  # defects only, without background
            # segmentation_visualize.py reads this line, so keep the format
            line = (f"epoch {epoch:3d}  {time.time() - start:5.1f}s  loss {total_loss / len(train):.3f}  "
                    f"defect mIoU {miou:.3f}  " +
                    "  ".join(f"{CLASSES[c][1]}={iou[c]:.2f}" for c in range(1, NUM_CLASSES)))
            print(line)
            print(line, file=log)
            if miou > best:
                best = miou
                torch.save(model.state_dict(), OUT / "best_unet.pt")
    print(f"best validation defect mIoU {best:.3f}, weights in {OUT / 'best_unet.pt'}")


if __name__ == "__main__":
    main()
