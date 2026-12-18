# Sewer Defect Segmentation: How to Use and Tweak the Scripts


## Terms

- **Segmentation:** predicting a class for every pixel of an image.
- **Mask:** an image holding the class number (0–8) of each pixel.
- **Epoch:** one pass over all training images.
- **Batch size:** the number of images processed in one step.
- **Augmentation:** random flips, rotations and brightness changes applied to training images, so the model generalises.
- **IoU (Intersection over Union):** overlap between the predicted and the true area of a class (0 = none, 1 = perfect).
- **mIoU:** mean IoU over the 8 defect classes, excluding background.
- **Loss:** a number measuring how wrong the prediction is. Training minimises it.
- **Learning rate:** how big each weight update is.
- **Encoder:** the part of the network that extracts image features. Ours is pretrained on ImageNet (everyday photos).

## Files

| File | Role |
|---|---|
| `src/segmentation_load_data.py` | Loads images and masks, class list (imported, not run) |
| `src/training/segmentation_train.py` | Trains the model |
| `src/evaluation/segmentation_visualize.py` | Tests the model and makes figures |
| `data/UK_data/` | Images and masks (not in git; add a local copy) |
| `src/evaluation/results/` | Output: `best_unet.pt`, `train_log.txt`, figures |

## Setup (once)

In the Anaconda Prompt:

```
conda activate dsaie
pip install segmentation-models-pytorch albumentations opencv-python scikit-learn
python -c "import torch; print(torch.cuda.is_available())"
```

The last command must print `True`.

## Run

```
python src/training/segmentation_train.py
python src/evaluation/segmentation_visualize.py
```

- **Training** takes about 40 minutes. It saves the epoch with the best validation mIoU to `best_unet.pt`, and writes `train_log.txt` automatically.
- **Evaluation** takes about 1 minute. It prints the test IoU per class and saves `test_iou_per_class.png`, `confusion_matrix.png`, `test_examples.png` and `training_curve.png`.
- Each run **overwrites** the previous results.

The data is split 70% train / 15% validation / 15% test. Validation picks the best epoch; test gives the final score.

## Main parameters: `segmentation_train.py`

| Line | Parameter | Default | Tweak |
|---|---|---|---|
| L28 | `EPOCHS` | 60 | 40 is enough (no gain after that) |
| L28 | `BS` (batch size) | 4 | Lower to 2 if the GPU runs out of memory |
| L29 | `H, W` (image size) | 384, 512 | Larger helps thin cracks but is slower; must be divisible by 32 |
| L38–39 | `random_state` | 42 | Change to test another data split |
| L44 | `Rotate(limit=15)` | ±15° | 5–15 is realistic. No vertical flips or large rotations: water must stay at the bottom. |
| L45 | `RandomBrightnessContrast(0.3, 0.3)` | ±30% | Lighting variation |
| L57 | Model `smp.Unet("efficientnet-b3", ...)` | U-Net, EfficientNet-B3 | Try `smp.UnetPlusPlus`, `smp.DeepLabV3Plus`; encoder `"efficientnet-b0"` (faster) or `"resnet34"` |
| L58–59 | Losses `DiceLoss` + `FocalLoss` | | Try `TverskyLoss("multiclass", alpha=0.3, beta=0.7)` instead of Dice, to miss fewer defect pixels |
| L61 | `max_lr` (learning rate) | 3e-4 | Range 1e-4 to 1e-3. This one counts, not `lr` on L60. |

To disable an augmentation (L43–47), put `#` in front of its line.

## Keep both scripts in sync ⚠️

| Setting | Train script | Visualize script |
|---|---|---|
| Data split | L38–39 | L87–88 |
| Image size | L29 | L30 |
| Model | L57 | L92 (with `encoder_weights=None`) |

If these don't match, the model fails to load or the test set contains training images.

## Useful changes

**Quick test run:** set `EPOCHS = 2` (L28).

**Test-time augmentation:** in the visualize script, replace L107 with the lines below. This averages the normal and the mirrored prediction.
```python
prob = model(x).softmax(1) + model(torch.flip(x, dims=[3])).softmax(1).flip(3)
pred = prob.argmax(1)[0].cpu().numpy().astype(np.uint8)
```

**Show weak classes more often:** replace L52–53 with:
```python
from torch.utils.data import WeightedRandomSampler
boost = {"crack": 2.0, "settled deposit": 2.0}
weights = [boost.get(s[3], 1.0) for s in train_s]
sampler = WeightedRandomSampler(weights, num_samples=len(train_s), replacement=True)
train_loader = DataLoader(SewerDataset(train_s, train_tf), BS, sampler=sampler, num_workers=4,
                          drop_last=True, persistent_workers=True)
```

## Experiments

- Change one thing per run.
- Before starting the next run, copy the results outside the repository:
  ```
  robocopy src\evaluation\results ..\SEWER_Project\runs\run02_name /E
  ```
- Per-class differences below about 0.1 can be noise (only 12–20 test images per class).
- **Baseline to beat:** test mIoU 0.499.

**Git:** `best_unet.pt` and `data/` are never committed. `train_log.txt` and the figures are tracked, so only commit them for results you want to share. To undo local changes to them: `git restore src/evaluation/results/`.

## Troubleshooting

| Problem | Fix |
|---|---|
| `No module named 'torch'` | Run `conda activate dsaie` |
| `CUDA out of memory` | Lower `BS` (L28) |
| `FileNotFoundError` in `data/UK_data` | Add the dataset locally |
| `Error(s) in loading state_dict` | Model in visualize L92 ≠ train L57 |
