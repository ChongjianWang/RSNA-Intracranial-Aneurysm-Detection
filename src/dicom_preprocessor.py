"""
DICOM preprocessing for RSNA 2025 competition.

Converts a directory of DICOM slices (single 3D DICOM or multiple 2D DICOM files)
into a fixed-size 3D numpy volume: (depth, height, width) = (32, 384, 384).
"""

import gc
import os
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pydicom
from scipy import ndimage

warnings.filterwarnings('ignore')


class DICOMPreprocessorKaggle:
    """DICOM preprocessing system for Kaggle Code Competition.

    Converts original DICOMPreprocessor logic to single series processing.
    """

    def __init__(self, target_shape: Tuple[int, int, int] = (32, 384, 384)):
        self.target_depth, self.target_height, self.target_width = target_shape

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------
    def load_dicom_series(self, series_path: str) -> Tuple[List[pydicom.Dataset], str]:
        """Load all valid DICOM files under *series_path*."""
        series_path = Path(series_path)
        series_name = series_path.name

        dicom_files: List[str] = []
        for root, _, files in os.walk(series_path):
            for file in files:
                if file.endswith('.dcm'):
                    dicom_files.append(os.path.join(root, file))

        if not dicom_files:
            raise ValueError(f"No DICOM files found in {series_path}")

        datasets: List[pydicom.Dataset] = []
        for filepath in dicom_files:
            try:
                ds = pydicom.dcmread(filepath, force=True)
                datasets.append(ds)
            except Exception:
                continue

        if not datasets:
            raise ValueError(f"No valid DICOM files in {series_path}")

        return datasets, series_name

    # ------------------------------------------------------------------
    # Slice ordering
    # ------------------------------------------------------------------
    def extract_slice_info(self, datasets: List[pydicom.Dataset]) -> List[Dict]:
        """Extract z-coordinate (from ImagePositionPatient or InstanceNumber)."""
        slice_info: List[Dict] = []

        for i, ds in enumerate(datasets):
            info: Dict = {
                'dataset': ds,
                'index': i,
                'instance_number': getattr(ds, 'InstanceNumber', i),
            }
            try:
                position = getattr(ds, 'ImagePositionPatient', None)
                if position is not None and len(position) >= 3:
                    info['z_position'] = float(position[2])
                else:
                    info['z_position'] = float(info['instance_number'])
            except Exception:
                info['z_position'] = float(i)

            slice_info.append(info)

        return slice_info

    @staticmethod
    def sort_slices_by_position(slice_info: List[Dict]) -> List[Dict]:
        """Sort slices by z-coordinate (ascending)."""
        return sorted(slice_info, key=lambda x: x['z_position'])

    # ------------------------------------------------------------------
    # Windowing / normalization
    # ------------------------------------------------------------------
    @staticmethod
    def get_windowing_params(ds: pydicom.Dataset,
                             img: Optional[np.ndarray] = None) -> Tuple[Optional[float], Optional[float]]:
        """Return (center, width) for CT; (None, None) for MR or unknown."""
        modality = getattr(ds, 'Modality', 'CT')
        if modality == 'CT':
            # CTA settings; kept for reference - see apply_windowing_or_normalize
            # for the actual normalization currently used.
            return "CT", "CT"  # sentinel values
        return None, None

    @staticmethod
    def apply_windowing_or_normalize(img: np.ndarray,
                                     center: Optional[float],
                                     width: Optional[float]) -> np.ndarray:
        """Statistical normalization: clip to percentiles, rescale to [0, 255] uint8."""
        # CT branch (center/width sentinel) and MR branch both use percentile norm.
        if center is not None and width is not None:
            # Hard-coded range (0, 500) matching the original CTA preset
            p1, p99 = 0, 500
        else:
            p1, p99 = np.percentile(img, [1, 99])

        if p99 > p1:
            normalized = np.clip(img, p1, p99)
            normalized = (normalized - p1) / (p99 - p1)
            return (normalized * 255).astype(np.uint8)

        img_min, img_max = img.min(), img.max()
        if img_max > img_min:
            normalized = (img - img_min) / (img_max - img_min)
            return (normalized * 255).astype(np.uint8)

        return np.zeros_like(img, dtype=np.uint8)

    # ------------------------------------------------------------------
    # Pixel extraction
    # ------------------------------------------------------------------
    @staticmethod
    def extract_pixel_array(ds: pydicom.Dataset) -> np.ndarray:
        """Extract a 2D float32 slice from a DICOM dataset."""
        img = ds.pixel_array.astype(np.float32)

        # 3D DICOM: pick the middle frame
        if img.ndim == 3:
            frame_idx = img.shape[0] // 2
            img = img[frame_idx]

        # Color -> grayscale
        if img.ndim == 3 and img.shape[-1] == 3:
            img = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)

        # RescaleSlope / RescaleIntercept (skipped in this pipeline)
        # slope, intercept forced to 1, 0 - kept as-is for compatibility
        return img

    # ------------------------------------------------------------------
    # 3D resize
    # ------------------------------------------------------------------
    def resize_volume_3d(self, volume: np.ndarray) -> np.ndarray:
        """Resize a 3D volume to (target_depth, target_height, target_width)."""
        current_shape = volume.shape
        target_shape = (self.target_depth, self.target_height, self.target_width)

        if current_shape == target_shape:
            return volume

        zoom_factors = [target_shape[i] / current_shape[i] for i in range(3)]
        resized_volume = ndimage.zoom(volume, zoom_factors, order=1, mode='nearest')

        resized_volume = resized_volume[:self.target_depth, :self.target_height, :self.target_width]

        pad_width = [
            (0, max(0, self.target_depth - resized_volume.shape[0])),
            (0, max(0, self.target_height - resized_volume.shape[1])),
            (0, max(0, self.target_width - resized_volume.shape[2])),
        ]
        if any(pw[1] > 0 for pw in pad_width):
            resized_volume = np.pad(resized_volume, pad_width, mode='edge')

        return resized_volume.astype(np.uint8)

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------
    def process_series(self, series_path: str) -> np.ndarray:
        """Process one DICOM series directory into a fixed-size 3D volume."""
        datasets, _ = self.load_dicom_series(series_path)
        first_img = datasets[0].pixel_array

        if len(datasets) == 1 and first_img.ndim == 3:
            return self._process_single_3d_dicom(datasets[0])
        return self._process_multiple_2d_dicoms(datasets)

    # ------------------------------------------------------------------
    # Internal - two flavours
    # ------------------------------------------------------------------
    def _process_single_3d_dicom(self, ds: pydicom.Dataset) -> np.ndarray:
        volume = ds.pixel_array.astype(np.float32)
        window_center, window_width = self.get_windowing_params(ds)

        processed_slices = [
            self.apply_windowing_or_normalize(volume[i], window_center, window_width)
            for i in range(volume.shape[0])
        ]
        volume = np.stack(processed_slices, axis=0)
        return self.resize_volume_3d(volume)

    def _process_multiple_2d_dicoms(self, datasets: List[pydicom.Dataset]) -> np.ndarray:
        slice_info = self.sort_slices_by_position(self.extract_slice_info(datasets))
        first_img = self.extract_pixel_array(slice_info[0]['dataset'])
        window_center, window_width = self.get_windowing_params(slice_info[0]['dataset'], first_img)

        processed_slices = []
        for slice_data in slice_info:
            ds = slice_data['dataset']
            img = self.extract_pixel_array(ds)
            processed_img = self.apply_windowing_or_normalize(img, window_center, window_width)
            resized_img = cv2.resize(processed_img, (self.target_width, self.target_height))
            processed_slices.append(resized_img)

        volume = np.stack(processed_slices, axis=0)
        return self.resize_volume_3d(volume)


# ------------------------------------------------------------------
# Module-level convenience functions (match original notebook API)
# ------------------------------------------------------------------
def process_dicom_series_kaggle(series_path: str,
                                target_shape: Tuple[int, int, int] = (32, 384, 384)) -> np.ndarray:
    preprocessor = DICOMPreprocessorKaggle(target_shape=target_shape)
    return preprocessor.process_series(series_path)


def process_dicom_series_safe(series_path: str,
                              target_shape: Tuple[int, int, int] = (32, 384, 384)) -> np.ndarray:
    """Safe DICOM processing with eager memory cleanup."""
    try:
        return process_dicom_series_kaggle(series_path, target_shape)
    finally:
        gc.collect()
