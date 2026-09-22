"""
Top-level inference entry point for the RSNA 2025 competition.

Usage inside a Kaggle notebook:

    from kaggle_evaluation import rsna_inference_server
    from src.inference import predict

    server = rsna_inference_server.RsnaInferenceServer(predict)
    server.serve()

For local use, see scripts/predict_cli.py (if present) or the predict()
function directly ¡ª it only requires a pre-loaded MODELS dict.
"""

import gc
import os
import shutil

import polars as pl

from .config import CFG, ID_COL, LABEL_COLS
from .dicom_preprocessor import process_dicom_series_safe
from .model import MODELS, TRANSFORM, load_models, predict_ensemble, release_cuda


def _empty_prediction_df(fill_value: float = 0.1) -> pl.DataFrame:
    """Return a conservative fallback dataframe with the correct schema."""
    return pl.DataFrame(
        data=[[fill_value] * len(LABEL_COLS)],
        schema=LABEL_COLS,
        orient='row',
    )


def _predict_inner(series_path: str) -> pl.DataFrame:
    """Core prediction logic ¡ª loads models lazily, processes DICOM, predicts."""
    global MODELS

    if not MODELS:
        load_models()

    series_id = os.path.basename(series_path)

    try:
        volume = process_dicom_series_safe(series_path, CFG.target_shape)
        final_pred = predict_ensemble(volume)

        predictions_df = pl.DataFrame(
            data=[[series_id] + final_pred.tolist()],
            schema=[ID_COL] + LABEL_COLS,
            orient='row',
        )
        # kaggle_evaluation expects only the label columns in the returned df
        return predictions_df.drop(ID_COL)

    except Exception:
        return _empty_prediction_df()


def predict(series_path: str) -> pl.DataFrame:
    """Top-level prediction function passed to the Kaggle evaluation server.

    Guarantees cleanup of the Kaggle shared directory and CUDA memory in a
    ``finally`` block so that one failed series never poisons the next.
    """
    try:
        return _predict_inner(series_path)
    except Exception:
        return _empty_prediction_df()
    finally:
        # Required to prevent "out of disk space" / "directory not empty" errors
        # from kaggle_evaluation when it reuses the shared directory.
        shared_dir = CFG.shared_dir
        if shared_dir:
            shutil.rmtree(shared_dir, ignore_errors=True)
            os.makedirs(shared_dir, exist_ok=True)

        release_cuda()
        gc.collect()
