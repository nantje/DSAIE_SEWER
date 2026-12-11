"""Evaluate src/evaluation/results/best_unet.pt on the held-out test images and save figures
to src/evaluation/results/ (plus the training curve, from train_log.txt in that folder).

Run after segmentation_train.py has finished (from any folder; paths are resolved from the repo root):
    python src/evaluation/segmentation_visualize.py
"""
import os
import re
import sys
from pathlib import Path

import albumentations as A
import cv2
import matplotlib
matplotlib.use("Agg")  # save figures to files; no window needed
import matplotlib.pyplot as plt
import numpy as np
import segmentation_models_pytorch as smp
import torch
from albumentations.pytorch import ToTensorV2
from matplotlib.patches import Patch
from sklearn.model_selection import train_test_split

REPO = Path(__file__).resolve().parents[2]  # DSAIE_SEWER/
sys.path.insert(0, str(REPO))
from src.segmentation_load_data import CLASSES, NUM_CLASSES, list_samples  # noqa: E402

ROOT = REPO / "data" / "UK_data"
OUT = REPO / "src" / "evaluation" / "results"  # weights and train_log.txt are read from here too
H, W = 384, 512
N_EXAMPLES = 12  # test images shown in the example grid

# One colour per class (RGB, 0-1); background is transparent in overlays
COLORS = np.array([
    [0, 0, 0],        # background
    [1.0, 0.0, 0.0],  # crack            red
    [1.0, 0.5, 0.0],  # fracture         orange
    [1.0, 1.0, 0.0],  # displaced joint  yellow
    [0.0, 0.8, 0.0],  # root             green
    [0.6, 0.3, 0.0],  # attached deposit brown
    [0.8, 0.0, 0.8],  # settled deposit  purple
    [0.0, 1.0, 1.0],  # obstacle         cyan
    [0.0, 0.3, 1.0],  # water level      blue
])
NAMES = [CLASSES[c][1] for c in range(NUM_CLASSES)]


def overlay(img, mask, alpha=0.5):
    """Blend class colours onto the RGB image wherever mask > 0."""
    out = img.astype(np.float32) / 255
    m = mask > 0
    out[m] = (1 - alpha) * out[m] + alpha * COLORS[mask[m]]
    return out


def plot_training_curve(log_path):
    """Plot per-epoch validation IoU from the console log of segmentation_train.py (if saved)."""
    raw = open(log_path, "rb").read()
    text = raw.decode("utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else raw.decode("utf-8", "ignore")
    epochs, miou, per_class = [], [], {n: [] for n in NAMES[1:]}
    for line in text.splitlines():
        m = re.search(r"epoch\s+(\d+).*defect mIoU ([\d.]+)", line)
        if not m:
            continue
        epochs.append(int(m.group(1))); miou.append(float(m.group(2)))
        for n in NAMES[1:]:
            v = re.search(re.escape(n) + r"=([\d.]+)", line)
            per_class[n].append(float(v.group(1)) if v else np.nan)
    if not epochs:
        print(f"No epoch lines found in {log_path}; skipping training curve.")
        return
    plt.figure(figsize=(10, 5))
    for c, n in enumerate(NAMES[1:], start=1):
        plt.plot(epochs, per_class[n], color=COLORS[c], lw=1, alpha=0.8, label=n)
    plt.plot(epochs, miou, color="black", lw=2.5, label="mean (defects)")
    plt.xlabel("epoch"); plt.ylabel("validation IoU"); plt.ylim(0, 1); plt.grid(alpha=0.3)
    plt.legend(fontsize=8, ncol=2); plt.title("Validation IoU during training"); plt.tight_layout()
    plt.savefig(OUT / "training_curve.png", dpi=150); plt.close()
    print(f"saved {OUT / 'training_curve.png'}")


def main():
    os.makedirs(OUT, exist_ok=True)

    # Recreate exactly the same split as segmentation_train.py (same stratification and random_state)
    samples = list_samples(ROOT)
    _, rest = train_test_split(samples, test_size=0.30, stratify=[s[3] for s in samples], random_state=42)
    _, test_s = train_test_split(rest, test_size=0.50, stratify=[s[3] for s in rest], random_state=42)
    print(f"test images: {len(test_s)}")

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = smp.Unet("efficientnet-b3", encoder_weights=None, in_channels=3, classes=NUM_CLASSES)
    model.load_state_dict(torch.load(OUT / "best_unet.pt", map_location=dev))
    model.to(dev).eval()
    tf = A.Compose([A.Resize(H, W), A.Normalize(), ToTensorV2()])

    conf = np.zeros((NUM_CLASSES, NUM_CLASSES), np.int64)  # rows = true class, cols = predicted
    examples = []
    rng = np.random.default_rng(0)
    show = set(rng.choice(len(test_s), size=min(N_EXAMPLES, len(test_s)), replace=False).tolist())

    with torch.no_grad():
        for i, (jpg, _, png, folder) in enumerate(test_s):
            img = cv2.cvtColor(cv2.imread(jpg), cv2.COLOR_BGR2RGB)
            true = cv2.imread(png, cv2.IMREAD_GRAYSCALE)
            x = tf(image=img)["image"].unsqueeze(0).to(dev)
            pred = model(x).argmax(1)[0].cpu().numpy().astype(np.uint8)
            # Back to the original resolution so it lines up with the true mask
            pred = cv2.resize(pred, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
            conf += np.bincount(true.ravel() * NUM_CLASSES + pred.ravel(),
                                minlength=NUM_CLASSES ** 2).reshape(NUM_CLASSES, NUM_CLASSES)
            if i in show:
                examples.append((img, true, pred, os.path.basename(jpg), folder))

    # ---- Test metrics -------------------------------------------------------
    tp = np.diag(conf); fp = conf.sum(0) - tp; fn = conf.sum(1) - tp
    iou = tp / np.maximum(tp + fp + fn, 1)
    print("\nTest IoU per class")
    for c in range(NUM_CLASSES):
        print(f"  {NAMES[c]:<17} {iou[c]:.3f}")
    print(f"  {'mean (defects)':<17} {iou[1:].mean():.3f}")

    plt.figure(figsize=(8, 4))
    plt.bar(NAMES[1:], iou[1:], color=COLORS[1:], edgecolor="black")
    plt.axhline(iou[1:].mean(), color="black", ls="--", label=f"mean = {iou[1:].mean():.2f}")
    plt.ylabel("test IoU"); plt.ylim(0, 1); plt.xticks(rotation=30, ha="right")
    plt.legend(); plt.title("Test IoU per defect class"); plt.tight_layout()
    plt.savefig(OUT / "test_iou_per_class.png", dpi=150); plt.close()

    # Confusion matrix, normalised per true class: row = what it really is, column = what the model said
    norm = conf / np.maximum(conf.sum(1, keepdims=True), 1)
    plt.figure(figsize=(8, 7))
    plt.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for r in range(NUM_CLASSES):
        for c in range(NUM_CLASSES):
            plt.text(c, r, f"{norm[r, c]:.2f}", ha="center", va="center", fontsize=7,
                     color="white" if norm[r, c] > 0.5 else "black")
    plt.xticks(range(NUM_CLASSES), NAMES, rotation=45, ha="right"); plt.yticks(range(NUM_CLASSES), NAMES)
    plt.xlabel("predicted class"); plt.ylabel("true class"); plt.colorbar(fraction=0.046)
    plt.title("Pixel confusion matrix (test, row-normalised)"); plt.tight_layout()
    plt.savefig(OUT / "confusion_matrix.png", dpi=150); plt.close()

    # ---- Example predictions: image | true mask | predicted mask -----------
    n = len(examples)
    fig, axes = plt.subplots(n, 3, figsize=(12, 3.2 * n))
    for r, (img, true, pred, name, folder) in enumerate(examples):
        for c, (data, title) in enumerate([(img / 255, f"{name} ({folder})"),
                                           (overlay(img, true), "true mask"),
                                           (overlay(img, pred), "prediction")]):
            axes[r, c].imshow(data); axes[r, c].set_title(title, fontsize=9); axes[r, c].axis("off")
    fig.legend(handles=[Patch(color=COLORS[c], label=NAMES[c]) for c in range(1, NUM_CLASSES)],
               loc="upper center", ncol=4, fontsize=9, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(OUT / "test_examples.png", dpi=110); plt.close(fig)

    log = OUT / "train_log.txt"
    if log.exists():
        plot_training_curve(log)
    print(f"\nFigures saved in {OUT}/")


if __name__ == "__main__":
    main()
