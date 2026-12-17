"""Model definitions for the metadata multiclass segmentation experiments."""

from typing import Optional

import segmentation_models_pytorch as smp
from torch import nn

if __package__:
    from .seg_data_load import NUM_CLASSES
else:
    from seg_data_load import NUM_CLASSES


MODELS = {
    "unet": smp.Unet,
    "unetplusplus": smp.UnetPlusPlus,
    "deeplabv3plus": smp.DeepLabV3Plus,
}


def get_model(
    model_name: str,
    *,
    encoder_name: str = "efficientnet-b3",
    encoder_weights: Optional[str] = "imagenet",
    num_classes: int = NUM_CLASSES,
) -> nn.Module:
    """Build an RGB model returning raw logits of shape (B, classes, H, W).

    Set encoder_weights=None for offline tests or before loading a full
    checkpoint. Use input dimensions divisible by 32 for all three models.
    """
    key = model_name.strip().lower().replace("-", "").replace("+", "plus")
    if key not in MODELS:
        raise ValueError(f"Unknown model {model_name!r}. Choose from {list(MODELS)}")

    return MODELS[key](
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=3,
        classes=num_classes,
        activation=None,  # Dice/Focal losses expect logits in our training loop.
    )