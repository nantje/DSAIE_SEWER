import time

import albumentations as A
import segmentation_models_pytorch as smp
import torch
from albumentations.pytorch import ToTensorV2
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from sewer_dataset import CLASSES, NUM_CLASSES, SewerDataset, list_samples

ROOT, EPOCHS, BS = "UK_data", 60, 4  # BS=4 fits a 4 GB GPU; try 8 if memory allows
H, W = 384, 512  # frames are ~492x369 with varying widths; both sides must be divisible by 32


def main():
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
        print(f"epoch {epoch:3d}  {time.time() - t0:5.1f}s  loss {loss.item():.3f}  defect mIoU {miou:.3f}  " +
              "  ".join(f"{CLASSES[c][1]}={iou[c]:.2f}" for c in range(1, NUM_CLASSES)))
        if miou > best:
            best = miou
            torch.save(model.state_dict(), "best_unet.pt")


if __name__ == "__main__":
    main()
