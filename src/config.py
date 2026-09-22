"""
Configuration constants and InferenceConfig class for RSNA 2025 competition.
"""

import os
from dataclasses import dataclass, field
from typing import Tuple, List, Optional, Dict


# ====================================================
# Competition constants
# ====================================================
ID_COL = 'SeriesInstanceUID'

LABEL_COLS: List[str] = [
    'Left Infraclinoid Internal Carotid Artery',
    'Right Infraclinoid Internal Carotid Artery',
    'Left Supraclinoid Internal Carotid Artery',
    'Right Supraclinoid Internal Carotid Artery',
    'Left Middle Cerebral Artery',
    'Right Middle Cerebral Artery',
    'Anterior Communicating Artery',
    'Left Anterior Cerebral Artery',
    'Right Anterior Cerebral Artery',
    'Left Posterior Communicating Artery',
    'Right Posterior Communicating Artery',
    'Basilar Tip',
    'Other Posterior Circulation',
    'Aneurysm Present',
]


@dataclass
class InferenceConfig:
    """Configuration for the inference pipeline.

    Environment variables override class defaults when set:
      - RSNA_MODEL_DIR: path to the directory containing fold .pth checkpoints
      - RSNA_SHARED_DIR: path used by Kaggle evaluation server for temp storage
    """

    # ---- Model settings ----
    model_name: str = "tf_efficientnetv2_s.in21k_ft_in1k"
    size: int = 384
    num_classes: int = len(LABEL_COLS)
    in_chans: int = 32

    # ---- Preprocessing settings ----
    target_shape: Tuple[int, int, int] = (32, 384, 384)  # (depth, height, width)

    # ---- Inference settings ----
    batch_size: int = 1
    use_amp: bool = True
    use_tta: bool = False  # TTA is prohibited due to left/right positional information

    # ---- Model paths (read from env var when available) ----
    model_dir: str = field(default_factory=lambda: os.environ.get("RSNA_MODEL_DIR", ""))

    # ---- Kaggle evaluation shared dir ----
    shared_dir: str = field(default_factory=lambda: os.environ.get("RSNA_SHARED_DIR", "/kaggle/shared"))

    # ---- Ensemble settings ----
    n_fold: int = 5
    trn_fold: List[int] = field(default_factory=lambda: [0, 1, 2, 3, 4])
    # None means equal weights for all folds
    ensemble_weights: Optional[Dict[int, float]] = None


# Module-level convenience alias, preserves original usage pattern
CFG = InferenceConfig()
