# RSNA Intracranial Aneurysm Detection - Inference Pipeline

Repository for the **RSNA 2025 Intracranial Aneurysm Detection** Kaggle competition.
This project contains a production-ready **inference pipeline** that takes a
directory of DICOM slices (a 3D volume) and returns per-series probabilities for
13 aneurysm-susceptible vessel locations plus one "Aneurysm Present" flag.

> **Status**: inference-only. Training code is intentionally not included.

---

## 1. Project structure

```
RSNA-Intracranial-Aneurysm-Detection/
|-- .gitignore
|-- requirements.txt
|-- kaggle_submission.py        # run this inside a Kaggle notebook
|-- README.md
`-- src/
    |-- __init__.py
    |-- config.py               # InferenceConfig + label constants
    |-- dicom_preprocessor.py   # DICOM -> (32, 384, 384) uint8 volume
    |-- model.py                # timm EfficientNetV2-S + 5-fold ensemble
    `-- inference.py            # predict() entry point
```

Pipeline overview:

```
DICOM series folder
        |
        v
DICOMPreprocessorKaggle  ->  (32, 384, 384) uint8 volume
        |
        v
Albumentations: resize + normalize + ToTensorV2
        |
        v
timm tf_efficientnetv2_s (32 input channels, 14 outputs)
        |
        v
5-fold ensemble -> sigmoid -> 14 probabilities
```

The 14 output columns:

1. Left / Right Infraclinoid Internal Carotid Artery
2. Left / Right Supraclinoid Internal Carotid Artery
3. Left / Right Middle Cerebral Artery
4. Anterior Communicating Artery
5. Left / Right Anterior Cerebral Artery
6. Left / Right Posterior Communicating Artery
7. Basilar Tip
8. Other Posterior Circulation
9. Aneurysm Present

TTA is **intentionally disabled** because left/right positional information must
be preserved (horizontal flip would swap anatomically distinct labels).

---

## 2. Setup

```bash
pip install -r requirements.txt
```

`kaggle_evaluation` is **not** installable from PyPI; the Kaggle Code
Competition runtime provides it automatically. `kaggle_submission.py` handles
its absence gracefully with a `try/except ImportError`.

### Environment variables

| Variable          | Default         | Purpose                                        |
| ----------------- | --------------- | ---------------------------------------------- |
| `RSNA_MODEL_DIR`  | `""` (empty)    | Directory containing the fold `.pth` files     |
| `RSNA_SHARED_DIR` | `/kaggle/shared`| Writable temp dir used by kaggle_evaluation    |

Checkpoint naming convention:

```
{model_name}_fold0_best.pth
{model_name}_fold1_best.pth
...
{model_name}_fold4_best.pth
```

Each checkpoint is a dict containing at least a `'model'` key with the state
dict, matching `torch.save({'model': state_dict, ...})`.

---

## 3. Kaggle submission

1. Create a new Kaggle **Code Competition** notebook for the RSNA 2025 task.
2. Upload your model checkpoints as a **Kaggle Dataset** (for example
   `rsna2025-effnetv2-32ch`) and attach the dataset to the notebook.
3. Add this repository to the notebook working directory (clone it or copy the
   `src/` folder and `kaggle_submission.py` into the notebook).
4. Point `RSNA_MODEL_DIR` at the attached dataset before running:

   ```python
   import os
   os.environ["RSNA_MODEL_DIR"] = "/kaggle/input/rsna2025-effnetv2-32ch"
   ```

5. Run the submission script:

   ```python
   !python kaggle_submission.py
   ```

   The script instantiates
   `kaggle_evaluation.rsna_inference_server.RsnaInferenceServer(predict)` and
   calls `serve()`; the evaluator invokes `src.inference.predict` once per
   test series.

---

## 4. Local usage (without the Kaggle server)

```python
from src.model import load_models, predict_ensemble
from src.dicom_preprocessor import process_dicom_series_safe

# Load all folds once
load_models()

# Predict one series
volume = process_dicom_series_safe("/path/to/dicom/series")
probs = predict_ensemble(volume)  # numpy array of shape (14,)
```

Set `RSNA_MODEL_DIR` (or assign `CFG.model_dir`) before calling `load_models()`.

---

## 5. Notes on the original notebook

The original Kaggle notebook contained notebook-shell commands that are not
valid Python:

```python
!tar -xf "/kaggle/input/pytorchlib1/pytorchlib" -C /tmp
!tar -xf "/kaggle/input/sometimesp/sometimesp" -C /tmp
!python /tmp/getre21.py
```

These are **not required** in the Kaggle Code Competition runtime: PyTorch,
timm, and albumentations are preinstalled. The corresponding dependencies are
listed in `requirements.txt`.

The two duplicate definitions of `process_dicom_series_safe` in the original
notebook were merged into one implementation in `src/dicom_preprocessor.py`.

---

## 6. Repository hygiene

- `.gitignore` excludes `*.pth`, `*.pt`, `*.ckpt`, `*.bin`, data directories,
  caches, and SSH key files. **Do not commit model weights, raw DICOM data, or
  private keys.**
- `kaggle_evaluation` is intentionally absent from `requirements.txt`.
