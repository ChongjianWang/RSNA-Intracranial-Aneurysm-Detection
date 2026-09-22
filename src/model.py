"""
Model loading and ensemble inference for RSNA 2025.

Supports a 5-fold timm EfficientNetV2-S model (32 input channels, 14 outputs).
Designed for Kaggle Code Competition; see also src/inference.py for the full
predict() entry point that plugs into kaggle_evaluation.
"""

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import autocast

import albumentations as A
from albumentations.pytorch import ToTensorV2
import timm

from .config import CFG


# ------------------------------------------------------------------
# Device
# ------------------------------------------------------------------
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ------------------------------------------------------------------
# Global state (matches original notebook pattern)
# ------------------------------------------------------------------
MODELS: Dict[int, nn.Module] = {}
TRANSFORM: Optional[A.Compose] = None


# ------------------------------------------------------------------
# Transforms
# ------------------------------------------------------------------
def get_inference_transform(size: int = None) -> A.Compose:
    """Return the Albumentations pipeline used at inference time.

    Defaults to CFG.size when *size* is not provided.
    """
    size = size or CFG.size
    return A.Compose([
        A.Resize(size, size),
        A.Normalize(),
        ToTensorV2(),
    ])


# ------------------------------------------------------------------
# Model loading
# ------------------------------------------------------------------
def load_model_fold(fold: int, model_dir: Optional[str] = None) -> nn.Module:
    """Load a single fold's best checkpoint."""
    model_dir = model_dir or CFG.model_dir
    if not model_dir:
        raise FileNotFoundError(
            "model_dir is empty - set CFG.model_dir or env var RSNA_MODEL_DIR"
        )

    model_path = Path(model_dir) / f'{CFG.model_name}_fold{fold}_best.pth'
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)

    model = timm.create_model(
        CFG.model_name,
        num_classes=CFG.num_classes,
        pretrained=False,
        in_chans=CFG.in_chans,
    )
    model.load_state_dict(checkpoint['model'])
    model = model.to(DEVICE)
    model.eval()
    return model


def load_models(model_dir: Optional[str] = None) -> None:
    """Load all fold models into the global MODELS dict and initialise TRANSFORM.

    Note: we call MODELS.clear() instead of rebinding MODELS to a new dict so
    that other modules holding ``from .model import MODELS`` references keep
    observing the same (now populated) mapping.
    """
    global TRANSFORM

    MODELS.clear()
    for fold in CFG.trn_fold:
        try:
            MODELS[fold] = load_model_fold(fold, model_dir)
        except Exception as exc:
            print(f"Warning: Could not load fold {fold}: {exc}")

    if not MODELS:
        raise ValueError("No models were loaded successfully")

    TRANSFORM = get_inference_transform()

    # Warm-up pass
    dummy = torch.randn(1, CFG.in_chans, CFG.size, CFG.size).to(DEVICE)
    with torch.no_grad():
        for model in MODELS.values():
            _ = model(dummy)


# ------------------------------------------------------------------
# Prediction
# ------------------------------------------------------------------
def predict_single_model(model: nn.Module, image: np.ndarray) -> np.ndarray:
    """Run a single model on a preprocessed volume.

    Args:
        image: 3D volume of shape (D, H, W) = (32, 384, 384) uint8.

    Returns:
        1D array of shape (num_classes,) containing sigmoid probabilities.
    """
    # (D,H,W) -> (H,W,D) to match Albumentations convention
    image = image.transpose(1, 2, 0)

    transformed = TRANSFORM(image=image)
    image_tensor = transformed['image']           # (D, H, W)
    image_tensor = image_tensor.unsqueeze(0).to(DEVICE)  # (1, D, H, W)

    with torch.no_grad():
        with autocast(enabled=CFG.use_amp):
            output = model(image_tensor)
            return torch.sigmoid(output).cpu().numpy().squeeze()


def predict_ensemble(image: np.ndarray) -> np.ndarray:
    """Ensemble prediction across all folds (weighted average)."""
    all_preds: List[np.ndarray] = []
    weights: List[float] = []

    for fold, model in MODELS.items():
        pred = predict_single_model(model, image)
        all_preds.append(pred)

        if CFG.ensemble_weights is not None:
            weights.append(CFG.ensemble_weights.get(fold, 1.0))
        else:
            weights.append(1.0)

    weights_arr = np.array(weights) / np.sum(weights)
    preds_arr = np.array(all_preds)
    return np.average(preds_arr, weights=weights_arr, axis=0)


# ------------------------------------------------------------------
# Cleanup helper (used by inference.py finally block)
# ------------------------------------------------------------------
def release_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
