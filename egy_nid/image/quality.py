"""Image and crop quality assessment. Quality is not OCR confidence."""

from __future__ import annotations

import numpy as np
import cv2


def laplacian_variance(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def assess_image(image: np.ndarray) -> dict:
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    h, w = gray.shape[:2]
    blur = laplacian_variance(gray)
    mean = float(gray.mean())
    std = float(gray.std())
    # crude glare: fraction of near-saturated pixels
    glare = float((gray > 245).mean())
    dark = float((gray < 25).mean())
    issues: list[str] = []
    if min(h, w) < 200:
        issues.append("resolution_too_low")
    if blur < 40:
        issues.append("blur")
    if glare > 0.12:
        issues.append("glare")
    if dark > 0.25:
        issues.append("shadows")
    if mean < 40:
        issues.append("too_dark")
    if mean > 220:
        issues.append("too_bright")
    if std < 12:
        issues.append("low_contrast")
    return {
        "width": w,
        "height": h,
        "blur_variance": blur,
        "brightness": mean,
        "contrast": std,
        "glare_fraction": glare,
        "dark_fraction": dark,
        "issues": issues,
        "usable": "resolution_too_low" not in issues,
    }


def assess_crop(crop: np.ndarray) -> dict:
    q = assess_image(crop)
    h, w = crop.shape[:2]
    if h < 16 or w < 24:
        q["issues"].append("crop_too_small")
        q["usable"] = False
    return q
