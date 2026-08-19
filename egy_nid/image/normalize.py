"""Aspect-ratio-preserving input normalization with letterboxing."""

from __future__ import annotations

import numpy as np
import cv2

from egy_nid.config import PROCESSING_MAX_SIDE
from egy_nid.types import TransformMeta


def letterbox(
    image: np.ndarray,
    max_side: int = PROCESSING_MAX_SIDE,
) -> tuple[np.ndarray, TransformMeta]:
    """Resize preserving aspect ratio; pad to a square processing canvas."""
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    h, w = image.shape[:2]
    scale = max_side / max(h, w)
    if scale > 1.0:
        scale = 1.0  # never upscale the full photo blindly
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    canvas = np.zeros((max_side, max_side, 3), dtype=np.uint8)
    pad_x = (max_side - new_w) // 2
    pad_y = (max_side - new_h) // 2
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
    meta = TransformMeta(
        original_width=w,
        original_height=h,
        processing_width=max_side,
        processing_height=max_side,
        scale=scale,
        padding_x=pad_x,
        padding_y=pad_y,
    )
    return canvas, meta


def original_to_processing(x: float, y: float, meta: TransformMeta) -> tuple[float, float]:
    return x * meta.scale + meta.padding_x, y * meta.scale + meta.padding_y


def processing_to_original(x: float, y: float, meta: TransformMeta) -> tuple[float, float]:
    return (x - meta.padding_x) / meta.scale, (y - meta.padding_y) / meta.scale
