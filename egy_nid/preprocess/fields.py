"""Independent field-specific preprocessing. Never one config for all fields."""

from __future__ import annotations

import numpy as np
import cv2


def _ensure_bgr(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img


def _upscale_if_small(img: np.ndarray, min_h: int = 48) -> np.ndarray:
    h, w = img.shape[:2]
    if h < min_h:
        scale = min_h / max(h, 1)
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
    return img


def variant_mild(img: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(_ensure_bgr(img), cv2.COLOR_BGR2GRAY)
    g = cv2.fastNlMeansDenoising(g, None, 5, 7, 21)
    g = cv2.normalize(g, None, 0, 255, cv2.NORM_MINMAX)
    return _upscale_if_small(g)


def variant_clahe(img: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(_ensure_bgr(img), cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    g = clahe.apply(g)
    g = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 8)
    return _upscale_if_small(g)


def variant_upscale_sharpen(img: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(_ensure_bgr(img), cv2.COLOR_BGR2GRAY)
    g = _upscale_if_small(g, 64)
    blur = cv2.GaussianBlur(g, (0, 0), 1.0)
    # mild unsharp — aggressive sharpening destroys Arabic dots
    return cv2.addWeighted(g, 1.25, blur, -0.25, 0)


def variant_illum(img: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(_ensure_bgr(img), cv2.COLOR_BGR2GRAY)
    bg = cv2.GaussianBlur(g, (0, 0), 25)
    g = cv2.divide(g, bg, scale=255)
    return _upscale_if_small(g)


def variant_rgb(img: np.ndarray) -> np.ndarray:
    return _upscale_if_small(_ensure_bgr(img), 48)


def variant_arabic_preserve(img: np.ndarray) -> np.ndarray:
    """Minimal processing to keep connected Arabic strokes and dots."""
    bgr = _ensure_bgr(img)
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    g = cv2.bilateralFilter(g, 5, 40, 40)
    return _upscale_if_small(g, 56)


VARIANTS = {
    "A_mild": variant_mild,
    "B_clahe": variant_clahe,
    "C_sharpen": variant_upscale_sharpen,
    "D_illum": variant_illum,
    "E_rgb": variant_rgb,
    "F_arabic": variant_arabic_preserve,
}

# Field → ordered variant names
FIELD_VARIANTS = {
    "national_id": ("A_mild", "D_illum", "B_clahe"),
    "name": ("F_arabic", "A_mild", "E_rgb"),
    "address": ("F_arabic", "D_illum", "A_mild"),
    "date_of_birth": ("A_mild", "B_clahe", "C_sharpen"),
    "gender": ("F_arabic", "A_mild"),
    "birth_governorate": ("F_arabic", "A_mild"),
    "profession": ("F_arabic", "A_mild"),
    "marital_status": ("F_arabic", "A_mild"),
    "religion": ("F_arabic", "A_mild"),
    "issue_date": ("A_mild", "B_clahe"),
    "expiry_date": ("A_mild", "B_clahe"),
    "barcode": ("E_rgb", "A_mild"),
}


def preprocess_field(field: str, crop: np.ndarray) -> list[tuple[str, np.ndarray]]:
    names = FIELD_VARIANTS.get(field, ("A_mild", "F_arabic"))
    return [(n, VARIANTS[n](crop)) for n in names]
