"""
Kaggle submission entry point for RSNA Intracranial Aneurysm Detection.

This script is designed to be run directly inside a Kaggle Code Competition
notebook. It:

  1. Imports the inference pipeline from ``src/``
  2. Connects ``predict()`` to the official Kaggle evaluation server
  3. ``serve()`` blocks until the Kaggle evaluator stops sending series paths

Environment variables (optional ！ all have sensible defaults for Kaggle):

  RSNA_MODEL_DIR   Directory holding fold checkpoints
                   e.g. ``/kaggle/input/rsna2025-effnetv2-32ch``
  RSNA_SHARED_DIR  Writable temp directory reused by kaggle_evaluation
                   (default: ``/kaggle/shared``)

Model checkpoints are NOT included in this repository. Point RSNA_MODEL_DIR
at the Kaggle Dataset you upload alongside this notebook.
"""

import os
import warnings

# ---------------------------------------------------------------------------
# 1. Notebook-level imports (kept flat so the whole script still works when
#    pasted directly into a single Kaggle notebook cell ！ no src/ package
#    needed, because kaggle notebooks have root sys.path)
# ---------------------------------------------------------------------------
import numpy as np  # noqa: F401  (used indirectly via torch/numpy ops)
import polars as pl  # noqa: F401
import cv2  # noqa: F401
import pydicom  # noqa: F401
import torch  # noqa: F401
import timm  # noqa: F401
import albumentations  # noqa: F401

from src.inference import predict  # main entry
from src.config import CFG


# ---------------------------------------------------------------------------
# 2. kaggle_evaluation ！ optional outside Kaggle
# ---------------------------------------------------------------------------
try:
    import kaggle_evaluation.rsna_inference_server as rsna_inference_server
    _KAGGLE_API_AVAILABLE = True
except ImportError:
    _KAGGLE_API_AVAILABLE = False
    print("Note: kaggle_evaluation is not installed ！ predict() still works "
          "standalone, but server.serve() will not be available.")


warnings.filterwarnings('ignore')


# ---------------------------------------------------------------------------
# 3. Optional one-shot eager model loading (reduces per-series latency)
# ---------------------------------------------------------------------------
def _preload_models() -> None:
    """Load all fold models once before serving. Skips silently if already loaded."""
    from src.model import MODELS, load_models
    if CFG.model_dir and not MODELS:
        load_models()


# ---------------------------------------------------------------------------
# 4. Main ！ invoked when running this file as a Kaggle notebook cell
# ---------------------------------------------------------------------------
if __name__ == '__main__' or __name__ == '__main__':
    # Kaggle notebooks execute scripts as __main__; regular python -m also hits here.
    if _KAGGLE_API_AVAILABLE:
        # Optional eager preload ！ set to False if you want the models loaded
        # lazily on the first predict() call.
        _preload_models()

        server = rsna_inference_server.RsnaInferenceServer(predict)
        server.serve()
    else:
        print("[kaggle_submission.py] kaggle_evaluation not available ！ "
              "skipping server.serve(). predict() is importable from src.inference.")
