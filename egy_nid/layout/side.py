"""Front / back classification from visual layout evidence only."""

from __future__ import annotations

import numpy as np
import cv2

from egy_nid.types import Side


def classify_side(canonical: np.ndarray) -> tuple[Side, float, dict]:
    """Heuristic: portrait blob on the left + dense text on the right → front.

    Back typically has a wide barcode/PDF417 band in the lower half.
    """
    h, w = canonical.shape[:2]
    gray = cv2.cvtColor(canonical, cv2.COLOR_BGR2GRAY)
    left = gray[:, : int(w * 0.32)]
    right = gray[:, int(w * 0.32) :]
    lower = gray[int(h * 0.52) :, :]

    # Skin-ish / photo variance on left
    left_std = float(left.std())
    right_edges = cv2.Canny(right, 50, 150)
    left_edges = cv2.Canny(left, 50, 150)
    edge_left = float(left_edges.mean())
    edge_right = float(right_edges.mean())

    # Horizontal run-length (barcode-like) in lower half
    _, thr = cv2.threshold(lower, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    row_var = float(np.var(thr.mean(axis=1)))
    col_transitions = np.abs(np.diff((thr < 128).astype(np.int16), axis=1)).mean()

    front_score = 0.0
    back_score = 0.0
    # Photo: moderate-high std, fewer edges than text
    # A real portrait is a compact mid-tone blob, not a barcode field
    if 25 < left_std < 70 and edge_left < 10:
        front_score += 0.25
    if edge_right > edge_left * 1.25 and col_transitions < 0.05:
        front_score += 0.30
    if edge_right > 8 and col_transitions < 0.05:
        front_score += 0.15

    if col_transitions > 0.08:
        back_score += 0.45
    if col_transitions > 0.04:
        back_score += 0.20
    if row_var < 2000 and col_transitions > 0.03:
        back_score += 0.20
    # Less left portrait contrast
    if left_std < 28:
        back_score += 0.15
    # Synthetic / printed barcode bands are high-contrast in the lower half
    lower_std = float(lower.std())
    if lower_std > 50 and edge_right < 18:
        back_score += 0.25

    cues = {
        "left_std": left_std,
        "edge_left": edge_left,
        "edge_right": edge_right,
        "col_transitions": float(col_transitions),
        "lower_row_var": row_var,
        "front_score": front_score,
        "back_score": back_score,
    }

    if abs(front_score - back_score) < 0.08:
        return Side.UNKNOWN, 0.45, cues
    if front_score > back_score:
        conf = min(0.98, 0.55 + (front_score - back_score))
        return Side.FRONT, conf, cues
    conf = min(0.98, 0.55 + (back_score - front_score))
    return Side.BACK, conf, cues
