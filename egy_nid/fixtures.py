"""Synthetic / redacted fixtures — never store real ID photographs."""

from __future__ import annotations

import numpy as np
import cv2

from egy_nid.config import CANONICAL_CARD_HEIGHT, CANONICAL_CARD_WIDTH
from egy_nid.validate.nid import make_valid_nid


def sample_nid() -> str:
    # 3 99 04 17 01 1234 + checksum  — 1999-04-17 Cairo, serial 1234 (even → أنثى)
    return make_valid_nid("2", 99, 4, 17, "01", "1235")  # odd last serial → male


def render_front_card(nid: str | None = None, name_ar: str = "محمد احمد علي") -> np.ndarray:
    nid = nid or sample_nid()
    w, h = CANONICAL_CARD_WIDTH, CANONICAL_CARD_HEIGHT
    img = np.full((h, w, 3), 230, np.uint8)
    cv2.rectangle(img, (8, 8), (w - 8, h - 8), (40, 80, 40), 4)
    # photo
    cv2.rectangle(img, (30, 100), (240, 400), (90, 90, 140), -1)
    cv2.rectangle(img, (30, 100), (240, 400), (20, 20, 20), 2)
    # header bar
    cv2.rectangle(img, (8, 8), (w - 8, 70), (30, 90, 30), -1)
    cv2.putText(img, "EGYPTIAN ID FRONT", (280, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    # name / address placeholders (latin stand-in + arabic if font missing)
    cv2.putText(img, name_ar, (280, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (10, 10, 10), 2)
    cv2.putText(img, "12 Tahrir St Cairo", (280, 230), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (10, 10, 10), 2)
    # DOB from nid
    century = 1900 if nid[0] == "2" else 2000
    y = century + int(nid[1:3])
    m = int(nid[3:5])
    d = int(nid[5:7])
    cv2.putText(img, f"{d:02d}-{m:02d}-{y:04d}", (280, 350), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (10, 10, 10), 2)
    cv2.putText(img, "M", (560, 350), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (10, 10, 10), 2)
    # NID digits large
    cv2.putText(img, nid, (200, 470), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 3)
    return img


def render_back_card() -> np.ndarray:
    w, h = CANONICAL_CARD_WIDTH, CANONICAL_CARD_HEIGHT
    img = np.full((h, w, 3), 236, np.uint8)
    cv2.rectangle(img, (8, 8), (w - 8, h - 8), (40, 40, 90), 4)
    cv2.putText(img, "EGYPTIAN ID BACK", (240, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2)
    cv2.putText(img, "Engineer", (80, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (10, 10, 10), 2)
    # barcode-like stripes
    y0 = int(h * 0.55)
    rng = np.random.default_rng(0)
    x = 60
    while x < w - 60:
        bw = int(rng.integers(2, 7))
        color = 0 if rng.random() > 0.4 else 255
        cv2.rectangle(img, (x, y0), (x + bw, h - 40), (color, color, color), -1)
        x += bw
    return img


def place_card_in_scene(
    card: np.ndarray,
    canvas_size: tuple[int, int],
    scale: float = 0.7,
    margin: int = 40,
    rotation_deg: float = 0.0,
    perspective: float = 0.0,
) -> np.ndarray:
    ch, cw = card.shape[:2]
    H, W = canvas_size[1], canvas_size[0]
    scene = np.full((H, W, 3), 40, np.uint8)
    # random-ish background texture
    noise = (np.random.default_rng(1).random((H, W, 3)) * 30).astype(np.uint8)
    scene = cv2.add(scene, noise)

    tw, th = int(cw * scale), int(ch * scale)
    resized = cv2.resize(card, (tw, th), interpolation=cv2.INTER_AREA)

    # perspective warp of the card itself
    src = np.float32([[0, 0], [tw - 1, 0], [tw - 1, th - 1], [0, th - 1]])
    k = perspective * min(tw, th)
    dst = np.float32(
        [
            [k, k * 0.3],
            [tw - 1 - k * 0.2, 0],
            [tw - 1, th - 1 - k * 0.4],
            [0, th - 1],
        ]
    )
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(resized, M, (tw, th), borderValue=(40, 40, 40))

    if abs(rotation_deg) > 0.1:
        rot = cv2.getRotationMatrix2D((tw / 2, th / 2), rotation_deg, 1.0)
        warped = cv2.warpAffine(warped, rot, (tw, th), borderValue=(40, 40, 40))

    x0 = max(0, min(W - tw, margin))
    y0 = max(0, min(H - th, margin))
    # clip if needed
    hh = min(th, H - y0)
    ww = min(tw, W - x0)
    # Card pixels: anything not the near-pure warp border color
    roi = scene[y0 : y0 + hh, x0 : x0 + ww]
    patch = warped[:hh, :ww]
    border = np.array([40, 40, 40], dtype=np.int16)
    mask = (np.abs(patch.astype(np.int16) - border).sum(axis=2) > 12).astype(np.uint8)
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=1)
    for c in range(3):
        roi[:, :, c] = np.where(mask > 0, patch[:, :, c], roi[:, :, c])
    scene[y0 : y0 + hh, x0 : x0 + ww] = roi
    return scene
