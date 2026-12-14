from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


def load_checkpoint(
    ckpt_path: str | Path,
    model: nn.Module | None = None,
    device: str | torch.device = "cpu",
    strict: bool = True,
    weights_only: bool = False,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    
    """Load a PyTorch checkpoint, extract its state_dict, and optionally load weights into a model.

    Args:
        ckpt_path: Path to the ``.pth`` / ``.pt`` checkpoint file.
        model: Optional PyTorch module to load the extracted weights into.
        device: Target device for loading tensors (e.g., ``"cpu"`` or ``"cuda"``).
        strict: Passed to ``model.load_state_dict`` when ``model`` is provided.
        weights_only: Passed to ``torch.load``; set to ``False`` for legacy checkpoints
            containing extra metadata or non-tensor objects.

    Returns:
        A tuple ``(state_dict, hyper_parameters)`` where ``state_dict`` maps parameter
        names to tensors and ``hyper_parameters`` is a dictionary (empty if absent).
    """
    # Load checkpoint onto the requested device first to avoid unexpected GPU memory spikes
    ckpt = torch.load(Path(ckpt_path), map_location=device, weights_only=weights_only)

    hyper_parameters: dict[str, Any] = {}
    state_dict: dict[str, torch.Tensor] | None = None

    if isinstance(ckpt, dict):
        # Extract hyper-parameters if present in the checkpoint dictionary
        hp = ckpt.get("hyper_parameters")
        if isinstance(hp, dict):
            hyper_parameters = hp

        # Look for common wrapper keys before assuming a flat state_dict
        for candidate_key in ("state_dict", "model_state_dict", "model", "weights"):
            candidate = ckpt.get(candidate_key)
            if isinstance(candidate, dict) and candidate:
                first_val = next(iter(candidate.values()))
                if torch.is_tensor(first_val):
                    state_dict = candidate
                    break

        # Fallback: treat top-level tensor entries as a raw state_dict
        if state_dict is None:
            state_dict = {k: v for k, v in ckpt.items() if torch.is_tensor(v)}

    if not state_dict:
        raise ValueError(f"Could not extract a valid state_dict from checkpoint: {ckpt_path}")

    if model is not None:
        # Load weights into the target model
        model.load_state_dict(state_dict, strict=strict)

    return state_dict, hyper_parameters