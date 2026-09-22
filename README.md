# RSNA Intracranial Aneurysm Detection ¡ª Inference Pipeline

Repository for the **RSNA 2025 Intracranial Aneurysm Detection** Kaggle competition.
This project contains a production-ready **inference pipeline** that takes a
directory of DICOM slices (3D volume) and returns per-series probabilities for
13 aneurysm-susceptible vessel locations + one "Aneurysm Present" flag.

> **Status**: inference-only. Training code is intentionally not included.

---

## 1. Architecture

```
Kaggle_RSNA2025/
©À©¤©¤ .gitignore
©À©¤©¤ requirements.txt
©À©¤©¤ kaggle_submission.py       ¡û run this inside a Kaggle notebook
©¸©¤©¤ src/
    ©À©¤©¤ __init__.py
    ©À©¤©¤ config.py              ¡û InferenceConfig + label constants
    ©À©¤©¤ dicom_preprocessor.py  ¡û DICOM ¡ú (32, 384, 384) uint8 volume
    ©À©¤©¤ model.py               ¡û timm EfficientNetV2-S + ensemble
    ©¸©¤©¤ inference.py           ¡û predict() entry point
```

Pipeline:

```
DICOM series folder ¡ú DICOMPreprocessorKaggle ¡ú (32, 384, 384) uint8 volume
                         ¡ý
            Albumentations resize+norm+ToTensorV2
                         ¡ý
     timm tf_efficientnetv2_s (32 input channels, 14 outputs)
                         ¡ý
                5-fold ensemble ¡ú sigmoid ¡ú 14 probabilities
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

TTA is **intentionally disabled** ¡ª left/right positional information must be preserved.

---

## 2. Setup

```bash
pip install -r requirements.txt
```

`kaggle_evaluation` is **not** installable via pip; the Kaggle Code Competition
runtime provides it automatically. The `kaggle_submission.py` script handles
this gracefully via a `try/except ImportError`.

### Environment variables

| Variable            | Default               | Purpose                                  |
| ------------------- | --------------------- | ---------------------------------------- |
| `RSNA_MODEL_DIR`    | `""` (empty)          | Directory containing fold `.pth` files   |
| `RSNA_SHARED_DIR`   | `/kaggle/shared`      | Writable temp dir used by kaggle_evaluation |

Model checkpoints follow the naming convention:

```
{model_name}_fold0_best.pth
{model_name}_fold1_best.pth
...
{model_name}_fold4_best.pth
```

The checkpoint file is expected to be a dict with at least a `'model'` key
containing the state dict (matching `torch.save({'model': state_dict, ...})`).

---

## 3. Kaggle submission

1. Create a new Kaggle **Code Competition** notebook for the RSNA 2025 task.
2. Upload your model checkpoints as a **Kaggle Dataset** (e.g.
   `rsna2025-effnetv2-32ch`) and attach it to the notebook.
3. Clone this repo into the notebook working directory, **or** paste the
   `src/` folder + `kaggle_submission.py` contents directly.
4. Set `RSNA_MODEL_DIR` to the attached dataset path, e.g.:

   ```python
   import os
   os.environ["RSNA_MODEL_DIR"] = "/kaggle/input/rsna2025-effnetv2-32ch"
   ```

5. Run:

   ```python
   !python kaggle_submission.py
   ```

   Or, inside a single notebook cell, invoke the entry point directly ¡ª
   `kaggle_evaluation.rsna_inference_server.RsnaInferenceServer.predict`
   calls `src.inference.predict`.

---

## 4. Local usage (no Kaggle server)

```python
from src.config import CFG
from src.model import load_models, predict_ensemble
from src.dicom_preprocessor import process_dicom_series_safe

# once
load_models()

# per-series
volume = process_dicom_series_safe("/path/to/dicom/series")
probs  = predict_ensemble(volume)  # shape (14,)
```

---

## 5. Notes on the original notebook

The original Kaggle notebook contained these non-Python artefacts:

```python
# notebook shell commands ¡ª removed
!tar -xf "/kaggle/input/pytorchlib1/pytorchlib" -C /tmp
!tar -xf "/kaggle/input/sometimesp/sometimesp" -C /tmp
!python /tmp/getre21.py
```

They are **not needed** in Kaggle Code Competition runtime ¡ª PyTorch, timm,
and albumentations are preinstalled. The equivalent runtime dependencies are
captured in `requirements.txt`.

---

## 6. Repository hygiene

- `.gitignore` excludes `*.pth`, `*.pt`, and large data directories ¡ª **do not
  commit model weights or raw DICOM data**.
- `kaggle_evaluation` is intentionally missing from `requirements.txt`. If you
  add a local script that depends on it, pin to the exact version Kaggle uses.
