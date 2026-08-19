"""Perspective correction into canonical card space."""

from __future__ import annotations

import numpy as np
import cv2

from egy_nid.config import CANONICAL_CARD_HEIGHT, CANONICAL_CARD_WIDTH


def rectify_card(processing_image: np.ndarray, corners: np.ndarray) -> dict:
    src = corners.astype(np.float32)
    dst = np.array(
        [
            [0, 0],
            [CANONICAL_CARD_WIDTH - 1, 0],
            [CANONICAL_CARD_WIDTH - 1, CANONICAL_CARD_HEIGHT - 1],
            [0, CANONICAL_CARD_HEIGHT - 1],
        ],
        dtype=np.float32,
    )
    H = cv2.getPerspectiveTransform(src, dst)
    H_inv = cv2.getPerspectiveTransform(dst, src)
    canonical = cv2.warpPerspective(
        processing_image,
        H,
        (CANONICAL_CARD_WIDTH, CANONICAL_CARD_HEIGHT),
        flags=cv2.INTER_LINEAR,
    )
    return {
        "canonical": canonical,
        "homography": H,
        "homography_inv": H_inv,
        "width": CANONICAL_CARD_WIDTH,
        "height": CANONICAL_CARD_HEIGHT,
    }


def canonical_to_processing(xy: np.ndarray, H_inv: np.ndarray) -> np.ndarray:
    pts = np.array(xy, dtype=np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H_inv).reshape(-1, 2)
