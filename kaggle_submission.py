"""
Kaggle submission entry point for RSNA Intracranial Aneurysm Detection.

Run this script inside a Kaggle Code Competition notebook session:

    !python kaggle_submission.py

It wires src.inference.predict into the official Kaggle evaluation server and
then blocks on server.serve() until the evaluator finishes.

Environment variables (set them before running the script):

  RSNA_MODEL_DIR   Directory holding the fold checkpoints, e.g.
                   /kaggle/input/rsna2025-effnetv2-32ch
  RSNA_SHARED_DIR  Writable temp directory reused by kaggle_evaluation
                   (default: /kaggle/shared)

Model checkpoints are NOT included in this repository. Upload them as a Kaggle
Dataset and point RSNA_MODEL_DIR at the attached dataset path.
"""

import warnings

from src.config import CFG
from src.inference import predict
from src.model import MODELS, load_models

try:
    import kaggle_evaluation.rsna_inference_server as rsna_inference_server
    _KAGGLE_API_AVAILABLE = True
except ImportError:
    _KAGGLE_API_AVAILABLE = False
    print(
        "Note: kaggle_evaluation is not installed, so server.serve() is "
        "unavailable. predict() can still be imported from src.inference."
    )

warnings.filterwarnings('ignore')


def _preload_models() -> None:
    """Eagerly load all fold models once before serving."""
    if CFG.model_dir and not MODELS:
        load_models()


if __name__ == '__main__':
    if _KAGGLE_API_AVAILABLE:
        _preload_models()
        server = rsna_inference_server.RsnaInferenceServer(predict)
        server.serve()
    else:
        print(
            "[kaggle_submission.py] kaggle_evaluation not available; "
            "skipping server.serve()."
        )
