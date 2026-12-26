# RSNA Intracranial Aneurysm Detection

**RSNA 2025** · [Kaggle competition](https://www.kaggle.com/competitions/rsna-intracranial-aneurysm-detection) · [Local inference](#local-inference) · [Kaggle submission](#kaggle-submission) · [Label order](src/config.py)

Given one DICOM series, this PyTorch pipeline estimates the probability of an aneurysm at **13 vascular locations** and returns a separate **Aneurysm Present** score. Each EfficientNetV2-S model sees 32 slices as channels of a single image. The ensemble averages the probabilities from up to five folds.

![One DICOM series becomes 32 input channels. EfficientNetV2-S produces 14 sigmoid scores per fold, averaged across loaded folds.](docs/pipeline.svg)

**Scope.** This repository contains preprocessing, inference and the Kaggle evaluation adapter. You supply the DICOM series and trained checkpoints. Training code and weights are outside this release. The project is intended for competition research only.

## Local inference

Install the [dependencies](requirements.txt) from the repository root in an isolated Python environment.

```bash
git clone https://github.com/ChongjianWang/RSNA-Intracranial-Aneurysm-Detection.git
cd RSNA-Intracranial-Aneurysm-Detection
python -m pip install -r requirements.txt
```

Point `load_models` at a directory of trusted PyTorch checkpoints. The loader expects a dictionary with the model state under `model`. For the default configuration, the first filename is `tf_efficientnetv2_s.in21k_ft_in1k_fold0_best.pth`. Replace `0` with the fold index through `4`.

```python
from src.config import CFG, LABEL_COLS
from src.dicom_preprocessor import process_dicom_series_safe
from src.model import MODELS, load_models, predict_ensemble

load_models(model_dir="/path/to/checkpoints")
print("Loaded folds", sorted(MODELS))

volume = process_dicom_series_safe("/path/to/one/series", CFG.target_shape)
scores = predict_ensemble(volume)

for label, score in zip(LABEL_COLS, scores):
    print(f"{label:<45} {score:.4f}")
```

Load the models once per process. To score additional series, repeat the preprocessing and prediction calls. The loader skips failed folds with a warning and raises an error if none load. Check `sorted(MODELS)` against `CFG.trn_fold` before reporting a five-fold result.

## How the prediction is computed

| Stage | Implementation |
| --- | --- |
| [Read the series](src/dicom_preprocessor.py) | Search the supplied directory recursively for `.dcm` files. For separate slices, sort by z-position and fall back to the instance number when position is missing. Keep each series in its own directory. |
| [Prepare the volume](src/dicom_preprocessor.py) | Clip CT pixel values to 0–500. For other modalities, use the 1st and 99th percentiles. Resample to a `uint8` array of shape `(32, 384, 384)`. |
| [Run the backbone](src/model.py) | Resize and normalize with Albumentations, then run a 32-channel, 2D EfficientNetV2-S on CUDA when available or CPU otherwise. Inference preserves left and right labels by avoiding horizontal flips. |
| [Combine folds](src/model.py) | Apply sigmoid to each fold's 14 logits and average the resulting probabilities. Defaults give each loaded fold equal weight. Set `CFG.ensemble_weights` to a dictionary keyed by fold index to change the weighting. |

### Output contract

`predict_ensemble` returns a NumPy vector of length 14 in [`LABEL_COLS` order](src/config.py). The first 13 values describe locations. The model learns a separate output for overall presence. Taking the maximum of the location scores gives a different quantity.

| Zero-based indices | Targets |
| --- | --- |
| 0–3 | Infraclinoid and supraclinoid internal carotid arteries, left then right for each pair |
| 4–6 | Left and right middle cerebral arteries, then anterior communicating artery |
| 7–10 | Anterior cerebral and posterior communicating arteries, left then right for each pair |
| 11–12 | Basilar tip and other posterior circulation |
| 13 | Aneurysm Present |

## Kaggle submission

Make [`src/`](src/) and [`kaggle_submission.py`](kaggle_submission.py) available in the notebook working directory. Attach the checkpoints as a Kaggle dataset and set the directory **before importing the configuration**. The competition environment supplies `kaggle_evaluation`.

```python
import os

os.environ["RSNA_MODEL_DIR"] = "/kaggle/input/your-checkpoint-dataset"
```

```bash
python kaggle_submission.py
```

The [server callback](src/inference.py) returns a one-row Polars DataFrame with 14 label columns. It omits `SeriesInstanceUID`. If the callback catches an exception, it fills every column with `0.1`. Use the local example to surface the underlying error when debugging a uniform result.

> **Temporary storage** · The callback deletes and recreates `RSNA_SHARED_DIR` after every request. Keep the default `/kaggle/shared` or use a dedicated, disposable directory. Keep datasets, checkpoints and source files elsewhere.
