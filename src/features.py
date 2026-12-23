"""Interpretable intensity, morphology, texture, and HOG descriptors.

Designed to run on CPU for paired brightfield (BF) and darkfield (DF)
single-cell microscopy patches.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
from skimage.feature import hog
from skimage.filters import sobel, threshold_otsu
from skimage.measure import label, regionprops


def _safe_float(val: float) -> float:
    return float(val) if np.isfinite(val) else 0.0


def extract_channel_features(image: np.ndarray, prefix: str) -> Dict[str, float]:
    """Extract interpretable scalar features from a single 2D grayscale cell image."""
    img = np.asarray(image, dtype=np.float32)
    if img.ndim != 2:
        raise ValueError(f"Expected 2D grayscale image, got shape {img.shape}")

    if img.max() > img.min():
        norm = (img - img.min()) / (img.max() - img.min())
    else:
        norm = np.zeros_like(img)

    # Intensity & optical contrast
    q25, q50, q75 = np.percentile(norm, [25, 50, 75])
    feats: Dict[str, float] = {
        f"{prefix}_mean": _safe_float(norm.mean()),
        f"{prefix}_std": _safe_float(norm.std()),
        f"{prefix}_median": _safe_float(q50),
        f"{prefix}_iqr": _safe_float(q75 - q25),
        f"{prefix}_p95": _safe_float(np.percentile(norm, 95)),
    }

    # Gradient / texture heterogeneity proxy
    edges = sobel(norm)
    feats[f"{prefix}_edge_mean"] = _safe_float(edges.mean())
    feats[f"{prefix}_edge_std"] = _safe_float(edges.std())

    # Simple foreground morphology via Otsu thresholding (largest component)
    try:
        thresh = threshold_otsu(norm)
        mask = norm > thresh
    except Exception:
        mask = norm > norm.mean()

    labeled = label(mask)
    regions = regionprops(labeled)
    if regions:
        largest = max(regions, key=lambda r: r.area)
        area = float(largest.area)
        perimeter = float(largest.perimeter) if largest.perimeter > 0 else 1.0
        circularity = 4.0 * np.pi * area / (perimeter**2)
        minr, minc, maxr, maxc = largest.bbox
        height = max(maxr - minr, 1)
        width = max(maxc - minc, 1)
        aspect_ratio = max(height, width) / min(height, width)
        feats[f"{prefix}_area"] = _safe_float(area)
        feats[f"{prefix}_circularity"] = _safe_float(circularity)
        feats[f"{prefix}_aspect_ratio"] = _safe_float(aspect_ratio)
        feats[f"{prefix}_eccentricity"] = _safe_float(largest.eccentricity)
        feats[f"{prefix}_solidity"] = _safe_float(largest.solidity)
    else:
        for key in ("area", "circularity", "aspect_ratio", "eccentricity", "solidity"):
            feats[f"{prefix}_{key}"] = 0.0

    # Compact HOG summary descriptors
    try:
        hog_vec = hog(
            norm,
            orientations=8,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            feature_vector=True,
        )
        feats[f"{prefix}_hog_mean"] = _safe_float(hog_vec.mean())
        feats[f"{prefix}_hog_std"] = _safe_float(hog_vec.std())
        feats[f"{prefix}_hog_max"] = _safe_float(hog_vec.max())
    except Exception:
        feats[f"{prefix}_hog_mean"] = 0.0
        feats[f"{prefix}_hog_std"] = 0.0
        feats[f"{prefix}_hog_max"] = 0.0

    return feats
