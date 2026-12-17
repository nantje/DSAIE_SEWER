# ============================================================
# 1. Import libraries
# ============================================================

import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import albumentations as A
from albumentations.pytorch import ToTensorV2

from sklearn.model_selection import train_test_split

import segmentation_models_pytorch as smp

from seg_data_load import SewerDataset, list_samples, NUM_CLASSES
from seg_models import get_model




# ============================================================
# 2. Hyperparameters and configuration
# ============================================================

# Data paths
DATA_ROOT = "D:/CEGM2003/sewerproject/UK_data"
RESULTS_ROOT = "results"

# Model configuration
MODEL_NAME = "unetplusplus"
ENCODER_NAME = "efficientnet-b3"
ENCODER_WEIGHTS = "imagenet"

# Image configuration
HEIGHT = 384
WIDTH = 512

# Dataset splitting
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Training hyperparameters
BATCH_SIZE = 4
EPOCHS = 60
MAX_LR = 3e-4
WEIGHT_DECAY = 1e-4

# Reproducibility
SEED = 42

# DataLoader settings
NUM_WORKERS = 0




# ============================================================
# 3. Random seed and device settings
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed(SEED)

# Device configuration
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"Using device: {DEVICE}")

if DEVICE.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")



# ============================================================
# 4. Dataset splitting
# ============================================================

# Load all samples
samples = list_samples(DATA_ROOT)

# Extract folder labels
labels = [sample[3] for sample in samples]

# Split into training and temporary sets
train_samples, temp_samples = train_test_split(
    samples,
    test_size=VAL_RATIO + TEST_RATIO,
    random_state=SEED,
    stratify=labels
)

# Extract temporary set labels
temp_labels = [sample[3] for sample in temp_samples]

# Split into validation and test sets
val_samples, test_samples = train_test_split(
    temp_samples,
    test_size=TEST_RATIO / (VAL_RATIO + TEST_RATIO),
    random_state=SEED,
    stratify=temp_labels
)

# Check dataset sizes
print(f"Total samples:      {len(samples)}")
print(f"Training samples:   {len(train_samples)}")
print(f"Validation samples: {len(val_samples)}")
print(f"Testing samples:    {len(test_samples)}")




# ============================================================
# 5. Data augmentation and preprocessing
# ============================================================

# Training transformations
train_transform = A.Compose([
    A.Resize(height=HEIGHT, width=WIDTH),

    A.HorizontalFlip(p=0.5),

    A.Rotate(limit=15, p=0.5),

    A.RandomBrightnessContrast(
        brightness_limit=0.3,
        contrast_limit=0.3,
        p=0.5
    ),

    A.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225)
    ),

    ToTensorV2()
])


# Validation and testing transformations
eval_transform = A.Compose([
    A.Resize(height=HEIGHT, width=WIDTH),

    A.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225)
    ),

    ToTensorV2()
])




# ============================================================
# 6. Dataset and DataLoader
# ============================================================

# Create datasets
train_dataset = SewerDataset(
    train_samples,
    transform=train_transform
)

val_dataset = SewerDataset(
    val_samples,
    transform=eval_transform
)

test_dataset = SewerDataset(
    test_samples,
    transform=eval_transform
)


# Create DataLoaders
train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=(DEVICE.type == "cuda")
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=(DEVICE.type == "cuda")
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=(DEVICE.type == "cuda")
)


# Check DataLoader
print(f"Training batches:   {len(train_loader)}")
print(f"Validation batches: {len(val_loader)}")
print(f"Testing batches:    {len(test_loader)}")




# ============================================================
# 7. Model initialization
# ============================================================

# Initialize model
model = get_model(
    model_name=MODEL_NAME,
    encoder_name=ENCODER_NAME,
    encoder_weights=ENCODER_WEIGHTS,
    num_classes=NUM_CLASSES
)

# Move model to device
model = model.to(DEVICE)

# Count model parameters
total_params = sum(
    p.numel() for p in model.parameters()
)

trainable_params = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)

# Print model information
print(f"Model: {MODEL_NAME}")
print(f"Encoder: {ENCODER_NAME}")
print(f"Pretrained weights: {ENCODER_WEIGHTS}")
print(f"Number of classes: {NUM_CLASSES}")
print(f"Total parameters: {total_params:,}")
print(f"Trainable parameters: {trainable_params:,}")  



# ============================================================
# 8. Loss function
# ============================================================

# Dice Loss
dice_loss = smp.losses.DiceLoss(
    mode="multiclass",
    from_logits=True
)

# Focal Loss
focal_loss = smp.losses.FocalLoss(
    mode="multiclass",
    gamma=2.0
)

# Combined Loss
def criterion(outputs, masks):
    loss_dice = dice_loss(outputs, masks)
    loss_focal = focal_loss(outputs, masks)

    return loss_dice + loss_focal




# ============================================================
# 9. Optimizer and learning rate scheduler
# ============================================================

# Optimizer
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=MAX_LR,
    weight_decay=WEIGHT_DECAY
)

# Learning rate scheduler
scheduler = torch.optim.lr_scheduler.OneCycleLR(
    optimizer,
    max_lr=MAX_LR,
    epochs=EPOCHS,
    steps_per_epoch=len(train_loader),
    pct_start=0.3,
    anneal_strategy="cos"
)





# ============================================================
# 10. Evaluation metrics
# ============================================================

def update_confusion_matrix(conf_matrix, outputs, masks):

    # Convert logits to predicted class indices
    preds = torch.argmax(outputs, dim=1)

    # Flatten predictions and ground truth
    preds = preds.reshape(-1)
    masks = masks.reshape(-1)

    # Update confusion matrix
    indices = masks * NUM_CLASSES + preds

    conf_matrix += torch.bincount(
        indices,
        minlength=NUM_CLASSES ** 2
    ).reshape(NUM_CLASSES, NUM_CLASSES)

    return conf_matrix


def calculate_iou(conf_matrix):

    # True positives
    tp = conf_matrix.diag()

    # False positives
    fp = conf_matrix.sum(dim=0) - tp

    # False negatives
    fn = conf_matrix.sum(dim=1) - tp

    # Calculate IoU for each class
    union = tp + fp + fn

    iou = tp.float() / union.float()

    # Calculate mean IoU excluding background
    miou = torch.nanmean(iou[1:])

    return iou, miou