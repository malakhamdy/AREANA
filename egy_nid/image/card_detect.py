"""Card quadrilateral detection on the processing canvas."""

from __future__ import annotations

import numpy as np
import cv2

from egy_nid.config import CANONICAL_CARD_HEIGHT, CANONICAL_CARD_WIDTH


def _order_corners(pts: np.ndarray) -> np.ndarray:
    """Return corners TL, TR, BR, BL."""
    pts = pts.reshape(4, 2).astype(np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).reshape(-1)
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(diff)]
    bl = pts[np.argmax(diff)]
    return np.stack([tl, tr, br, bl]).astype(np.float32)


def _score_quad(pts: np.ndarray, img_shape: tuple[int, int]) -> float:
    h, w = img_shape[:2]
    ordered = _order_corners(pts)
    width_top = np.linalg.norm(ordered[1] - ordered[0])
    width_bot = np.linalg.norm(ordered[2] - ordered[3])
    height_l = np.linalg.norm(ordered[3] - ordered[0])
    height_r = np.linalg.norm(ordered[2] - ordered[1])
    avg_w = (width_top + width_bot) / 2
    avg_h = (height_l + height_r) / 2
    if avg_w < 40 or avg_h < 25:
        return 0.0
    area = avg_w * avg_h
    img_area = float(w * h)
    area_ratio = area / img_area
    if area_ratio < 0.02 or area_ratio > 0.82:
        return 0.0
    aspect = avg_w / max(avg_h, 1e-6)
    target = CANONICAL_CARD_WIDTH / CANONICAL_CARD_HEIGHT
    aspect_score = max(0.0, 1.0 - abs(aspect - target) / target)
    # Prefer a card-sized object, not the entire photograph frame
    if 0.04 <= area_ratio <= 0.62:
        area_score = 1.0
    else:
        area_score = max(0.0, 1.0 - abs(area_ratio - 0.28) / 0.55)
    return 0.70 * aspect_score + 0.30 * area_score


def detect_card(processing_image: np.ndarray) -> dict:
    """Detect a card quadrilateral. Falls back to a padded full-frame quad."""
    img = processing_image
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    nz = cv2.findNonZero((gray > 5).astype(np.uint8))
    content_rect = cv2.boundingRect(nz) if nz is not None else None
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 40, 140)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    best_score = 0.0
    for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:30]:
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) != 4:
            rect = cv2.minAreaRect(cnt)
            approx = cv2.boxPoints(rect).reshape(4, 1, 2)
        score = _score_quad(approx, img.shape)
        if content_rect is not None:
            cx, cy, cw, ch = content_rect
            ordered = _order_corners(approx)
            minx, miny = ordered[:, 0].min(), ordered[:, 1].min()
            maxx, maxy = ordered[:, 0].max(), ordered[:, 1].max()
            if abs(minx - cx) < 18 and abs(miny - cy) < 18 and abs(maxx - (cx + cw)) < 18 and abs(maxy - (cy + ch)) < 18:
                score *= 0.35  # this is the photograph frame, not the plastic card
        if score > best_score:
            best_score = score
            best = approx

    # Bright-document pass: IDs are usually lighter than a cluttered scene
    bright = cv2.threshold(blur, 140, 255, cv2.THRESH_BINARY)[1]
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    bcnts, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in sorted(bcnts, key=cv2.contourArea, reverse=True)[:10]:
        rect = cv2.minAreaRect(cnt)
        approx = cv2.boxPoints(rect).reshape(4, 1, 2)
        score = _score_quad(approx, img.shape) + 0.08
        if content_rect is not None:
            cx, cy, cw, ch = content_rect
            ordered = _order_corners(approx)
            minx, miny = ordered[:, 0].min(), ordered[:, 1].min()
            maxx, maxy = ordered[:, 0].max(), ordered[:, 1].max()
            if abs(minx - cx) < 18 and abs(miny - cy) < 18 and abs(maxx - (cx + cw)) < 18 and abs(maxy - (cy + ch)) < 18:
                score *= 0.35
        if score > best_score:
            best_score = score
            best = approx

    if best is None or best_score < 0.15:
        # Fallback: largest high-contrast region via Otsu, else padded frame
        _, thr = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if thr.mean() > 127:
            thr = 255 - thr
        contours, _ = cv2.findContours(thr, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            cnt = max(contours, key=cv2.contourArea)
            rect = cv2.minAreaRect(cnt)
            best = cv2.boxPoints(rect).reshape(4, 1, 2)
            best_score = max(best_score, _score_quad(best, img.shape))
        if best is None or best_score < 0.08:
            m = int(min(w, h) * 0.04)
            best = np.array([[[m, m]], [[w - m, m]], [[w - m, h - m]], [[m, h - m]]], dtype=np.float32)
            best_score = 0.2

    corners = _order_corners(best)
    return {
        "corners": corners,  # processing canvas coords TL TR BR BL
        "confidence": float(min(1.0, best_score)),
        "coordinate_space": "processing_canvas",
    }


def draw_card(image: np.ndarray, corners: np.ndarray) -> np.ndarray:
    vis = image.copy()
    pts = corners.astype(np.int32)
    cv2.polylines(vis, [pts], True, (0, 220, 80), 3)
    for i, p in enumerate(pts):
        cv2.circle(vis, tuple(p), 8, (0, 0, 255), -1)
        cv2.putText(vis, ["TL", "TR", "BR", "BL"][i], tuple(p + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    return vis
