"""Dynamic field localization on the canonical card."""

from __future__ import annotations

import numpy as np
import cv2

from egy_nid.config import CANONICAL_CARD_HEIGHT, CANONICAL_CARD_WIDTH
from egy_nid.layout.templates import Template
from egy_nid.types import BBox, CoordinateSpace


def _tighten_text_region(gray: np.ndarray, bbox: BBox, pad_frac: float = 0.04) -> BBox:
    x, y, w, h = int(bbox.x), int(bbox.y), int(bbox.w), int(bbox.h)
    H, W = gray.shape[:2]
    x0 = max(0, x)
    y0 = max(0, y)
    x1 = min(W, x + w)
    y1 = min(H, y + h)
    roi = gray[y0:y1, x0:x1]
    if roi.size == 0:
        return bbox
    blur = cv2.GaussianBlur(roi, (3, 3), 0)
    edges = cv2.Canny(blur, 40, 120)
    ys, xs = np.where(edges > 0)
    if len(xs) < 12:
        return bbox
    minx, maxx = int(xs.min()), int(xs.max())
    miny, maxy = int(ys.min()), int(ys.max())
    pw = int((maxx - minx) * pad_frac) + 4
    ph = int((maxy - miny) * pad_frac) + 3
    nx = max(0, x0 + minx - pw)
    ny = max(0, y0 + miny - ph)
    nw = min(W - nx, maxx - minx + 2 * pw)
    nh = min(H - ny, maxy - miny + 2 * ph)
    if nw < 8 or nh < 8:
        return bbox
    return BBox(float(nx), float(ny), float(nw), float(nh), CoordinateSpace.CANONICAL_CARD)


def localize_fields(canonical: np.ndarray, template: Template) -> dict[str, dict]:
    gray = cv2.cvtColor(canonical, cv2.COLOR_BGR2GRAY)
    out: dict[str, dict] = {}
    for spec in template.fields:
        bbox = spec.to_bbox(CANONICAL_CARD_WIDTH, CANONICAL_CARD_HEIGHT)
        loc_conf = 0.72
        if spec.kind != "photo":
            tight = _tighten_text_region(gray, bbox)
            # only accept tighten if it stays mostly inside the template region
            ix0 = max(bbox.x, tight.x)
            iy0 = max(bbox.y, tight.y)
            ix1 = min(bbox.x + bbox.w, tight.x + tight.w)
            iy1 = min(bbox.y + bbox.h, tight.y + tight.h)
            inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
            union = bbox.w * bbox.h + tight.w * tight.h - inter
            iou = inter / union if union else 0
            if iou > 0.15:
                bbox = tight
                loc_conf = min(0.95, 0.72 + 0.2 * iou)
        out[spec.name] = {
            "bbox": bbox,
            "kind": spec.kind,
            "required": spec.required,
            "localization_confidence": loc_conf,
            "normalized": {
                "x": bbox.x / CANONICAL_CARD_WIDTH,
                "y": bbox.y / CANONICAL_CARD_HEIGHT,
                "w": bbox.w / CANONICAL_CARD_WIDTH,
                "h": bbox.h / CANONICAL_CARD_HEIGHT,
            },
        }
    return out


def crop_field(canonical: np.ndarray, bbox: BBox) -> np.ndarray:
    h, w = canonical.shape[:2]
    x0 = max(0, int(np.floor(bbox.x)))
    y0 = max(0, int(np.floor(bbox.y)))
    x1 = min(w, int(np.ceil(bbox.x + bbox.w)))
    y1 = min(h, int(np.ceil(bbox.y + bbox.h)))
    if x1 <= x0 or y1 <= y0:
        return np.zeros((8, 8, 3), dtype=np.uint8)
    return canonical[y0:y1, x0:x1].copy()
