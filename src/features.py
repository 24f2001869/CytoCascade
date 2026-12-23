"""Interpretable optical feature extraction for brightfield (BF) and darkfield (DF).

Methodological improvements:
  - Preserves raw-intensity summary features alongside normalized shape/texture features
    so absolute optical contrast is not discarded.
  - Supports explicit foreground polarity ('dark' for brightfield cells, 'bright' for
    darkfield scattering cells, or 'auto') rather than blindly assuming bright foreground.
  - Measures feature-extraction wall-clock latency separately from classifier inference.
"""

from __future__ import annotations

import time
from typing import Dict, Literal, Tuple

import cv2
import numpy as np

Polarity = Literal["bright", "dark", "auto"]


def _safe_float(val: float) -> float:
    return float(val) if np.isfinite(val) else 0.0


def _segment_foreground(norm_u8: np.ndarray, polarity: Polarity) -> np.ndarray:
    """Segment the single cell using Otsu thresholding with explicit polarity."""
    _, otsu_mask = cv2.threshold(norm_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if polarity == "bright":
        return otsu_mask > 0
    if polarity == "dark":
        return otsu_mask == 0

    # Auto polarity: assume cell occupies the interior rather than the image border.
    border = np.concatenate(
        [otsu_mask[0, :], otsu_mask[-1, :], otsu_mask[:, 0], otsu_mask[:, -1]]
    )
    if border.mean() > 127.5:
        return otsu_mask == 0
    return otsu_mask > 0


def _compute_gradient_orientation_hist(norm: np.ndarray, n_bins: int = 8) -> np.ndarray:
    """Compact gradient-orientation histogram (HOG-like) using Sobel derivatives."""
    gx = cv2.Sobel(norm, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(norm, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    ang = (np.arctan2(gy, gx) + np.pi) % np.pi  # unsigned [0, pi)
    hist, _ = np.histogram(ang, bins=n_bins, range=(0.0, np.pi), weights=mag)
    denom = hist.sum()
    return (hist / denom).astype(np.float32) if denom > 0 else np.zeros(n_bins, dtype=np.float32)


def extract_channel_features(
    image: np.ndarray,
    prefix: str,
    polarity: Polarity = "auto",
) -> Tuple[Dict[str, float], float]:
    """Extract raw-intensity, normalized-contrast, morphology, texture, and orientation features.

    Returns (feature_dict, extraction_time_seconds).
    """
    t0 = time.perf_counter()
    raw = np.asarray(image, dtype=np.float32)
    if raw.ndim == 3:
        raw = raw.mean(axis=2)
    if raw.ndim != 2:
        raise ValueError(f"Expected 2D grayscale image, got shape {raw.shape}")

    # 1. Raw intensity statistics (preserving absolute optical signal level)
    rq25, rq50, rq75 = np.percentile(raw, [25, 50, 75])
    feats: Dict[str, float] = {
        f"{prefix}_raw_mean": _safe_float(raw.mean()),
        f"{prefix}_raw_std": _safe_float(raw.std()),
        f"{prefix}_raw_median": _safe_float(rq50),
        f"{prefix}_raw_iqr": _safe_float(rq75 - rq25),
        f"{prefix}_raw_min": _safe_float(raw.min()),
        f"{prefix}_raw_max": _safe_float(raw.max()),
        f"{prefix}_raw_p95": _safe_float(np.percentile(raw, 95)),
        f"{prefix}_raw_range": _safe_float(raw.max() - raw.min()),
    }

    # 2. Normalized image for shape, edge, and orientation descriptors
    rmin, rmax = float(raw.min()), float(raw.max())
    if rmax > rmin:
        norm = (raw - rmin) / (rmax - rmin)
    else:
        norm = np.zeros_like(raw, dtype=np.float32)
    norm_u8 = np.clip(norm * 255.0, 0, 255).astype(np.uint8)

    feats[f"{prefix}_norm_mean"] = _safe_float(norm.mean())
    feats[f"{prefix}_norm_std"] = _safe_float(norm.std())

    # Texture / spatial heterogeneity via Sobel gradient magnitude
    gx = cv2.Sobel(norm, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(norm, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.hypot(gx, gy)
    feats[f"{prefix}_edge_mean"] = _safe_float(gmag.mean())
    feats[f"{prefix}_edge_std"] = _safe_float(gmag.std())
    feats[f"{prefix}_edge_p95"] = _safe_float(np.percentile(gmag, 95))

    # 3. Foreground morphology with explicit polarity
    mask = _segment_foreground(norm_u8, polarity=polarity)
    mask_u8 = mask.astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        largest = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(largest))
        perimeter = float(cv2.arcLength(largest, True))
        circularity = (4.0 * np.pi * area / (perimeter**2)) if perimeter > 0 else 0.0
        _, _, w, h = cv2.boundingRect(largest)
        aspect_ratio = max(w, h) / max(min(w, h), 1)
        hull = cv2.convexHull(largest)
        hull_area = float(cv2.contourArea(hull))
        solidity = (area / hull_area) if hull_area > 0 else 0.0
        feats[f"{prefix}_area"] = _safe_float(area)
        feats[f"{prefix}_perimeter"] = _safe_float(perimeter)
        feats[f"{prefix}_circularity"] = _safe_float(circularity)
        feats[f"{prefix}_aspect_ratio"] = _safe_float(aspect_ratio)
        feats[f"{prefix}_solidity"] = _safe_float(solidity)
        feats[f"{prefix}_fg_fraction"] = _safe_float(mask.mean())
    else:
        for key in ("area", "perimeter", "circularity", "aspect_ratio", "solidity", "fg_fraction"):
            feats[f"{prefix}_{key}"] = 0.0

    # 4. Compact 8-bin gradient-orientation summary
    ohist = _compute_gradient_orientation_hist(norm, n_bins=8)
    feats[f"{prefix}_orient_std"] = _safe_float(ohist.std())
    feats[f"{prefix}_orient_max"] = _safe_float(ohist.max())
    feats[f"{prefix}_orient_entropy"] = _safe_float(
        -np.sum(ohist[ohist > 0] * np.log(ohist[ohist > 0] + 1e-12))
    )

    elapsed = time.perf_counter() - t0
    return feats, elapsed
