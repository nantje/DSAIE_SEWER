"""PyTorch dataset for UK_data (CCTV sewer frames + LabelMe JSON + PNG class masks).

Layout:
    UK_data/images/<folder class>/<stem>.jpg   RGB frame
    UK_data/images/<folder class>/<stem>.json  LabelMe polygons (source annotation)
    UK_data/masks/<stem>_mask.png              8-bit class-index mask (what the model trains on)
"""
import json
import os

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

# Mask pixel value -> MSCC code / name (verified against the JSON labels)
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
CODE_TO_ID = {code: i for i, (code, _) in CLASSES.items() if code != "-"}



''' Each sample contains four items:
    ("UK_data/images/Crack/001.jpg",
        "UK_data/images/Crack/001.json",
        "UK_data/masks/001_mask.png",
        "Crack")
'''
def list_samples(root):
    """Return [(jpg_path, json_path, mask_path, folder_class), ...] for every image."""
    samples = []
    img_root = os.path.join(root, "images")
    for folder in sorted(os.listdir(img_root)):
        d = os.path.join(img_root, folder)
        for f in sorted(os.listdir(d)):
            if f.lower().endswith(".jpg"):
                stem = f[:-4]
                samples.append((os.path.join(d, f),
                                os.path.join(d, stem + ".json"),
                                os.path.join(root, "masks", stem + "_mask.png"),
                                folder))
    return samples




''' Rasterise the LabelMe polygons into a class-index mask (alternative to the PNGs).
    A simplified json annotation could be look like this:
    {
        "shapes": [
            {
                "label": "BAB",
                "points": [
                    [10, 20],
                    [15, 25],
                    [20, 40],
                    [12, 35]
                ]
            }
        ]
    }
    This means that a polygon is drawn with the points (10,20), (15,25), (20,40), (12,35) and filled with the class code "BAB" which corresponds to the pixel value 1 in the mask.
'''
def mask_from_json(json_path, shape):
    with open(json_path) as fh:
        j = json.load(fh)
    mask = np.zeros(shape[:2], np.uint8)
    for s in j["shapes"]:          # later shapes overwrite earlier ones where they overlap
        pts = np.round(np.array(s["points"])).astype(np.int32)
        cv2.fillPoly(mask, [pts], CODE_TO_ID[s["label"]])
    return mask


class SewerDataset(Dataset):
    def __init__(self, samples, transform=None, use_json=False):
        self.samples, self.transform, self.use_json = samples, transform, use_json

    def __len__(self):
        return len(self.samples)

# img: RGB frame (H x W x 3)
# mask: class-index mask (H x W) with pixel values in [0, NUM_CLASSES-1] where 0 is background and 1..NUM_CLASSES-1 are the MSCC codes
    def __getitem__(self, i):
        jpg, js, png, _ = self.samples[i]
        img = cv2.cvtColor(cv2.imread(jpg), cv2.COLOR_BGR2RGB)
        mask = mask_from_json(js, img.shape) if self.use_json else cv2.imread(png, cv2.IMREAD_GRAYSCALE)
        
        # augmentations: transforms image and mask together
        if self.transform:  
            out = self.transform(image=img, mask=mask)
            img, mask = out["image"], out["mask"]
        return img, torch.as_tensor(mask, dtype=torch.long)
