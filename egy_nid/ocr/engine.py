"""OCR engines: PaddleOCR (primary) + local numeric fallback.

Models are loaded once via EngineRegistry (Streamlit-cache friendly).
"""

from __future__ import annotations

import logging
import threading
from typing import Any

import cv2
import numpy as np

from egy_nid.ocr.normalize_ar import digits_only, normalize_arabic
from egy_nid.privacy import mask_nid
from egy_nid.types import OCRCandidate

logger = logging.getLogger("egy_nid.ocr")

_lock = threading.Lock()
_paddle = None
_paddle_failed = False


def detect_device() -> str:
    try:
        import paddle

        if paddle.device.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0:
            return "gpu"
    except Exception:
        pass
    return "cpu"


def _load_paddle():
    global _paddle, _paddle_failed
    if _paddle is not None or _paddle_failed:
        return _paddle
    with _lock:
        if _paddle is not None or _paddle_failed:
            return _paddle
        try:
            from paddleocr import PaddleOCR

            use_gpu = detect_device() == "gpu"
            kwargs: dict[str, Any] = {"lang": "ar", "use_angle_cls": True}
            # PaddleOCR API differs across versions
            try:
                _paddle = PaddleOCR(use_gpu=use_gpu, **kwargs)
            except TypeError:
                try:
                    _paddle = PaddleOCR(device="gpu" if use_gpu else "cpu", lang="ar")
                except TypeError:
                    _paddle = PaddleOCR(lang="ar")
            logger.info("PaddleOCR loaded on %s", detect_device())
        except Exception as exc:
            logger.warning("PaddleOCR unavailable: %s", exc)
            _paddle_failed = True
            _paddle = None
        return _paddle


class EngineRegistry:
    """Singleton-style registry so Streamlit reruns reuse models."""

    def __init__(self) -> None:
        self._ready = False

    def warmup(self) -> None:
        if not self._ready:
            _load_paddle()
            self._ready = True

    @property
    def paddle_available(self) -> bool:
        return _load_paddle() is not None


_REGISTRY = EngineRegistry()


def get_registry() -> EngineRegistry:
    return _REGISTRY


def _ocr_paddle(image: np.ndarray) -> tuple[str, float]:
    ocr = _load_paddle()
    if ocr is None:
        return "", 0.0
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    try:
        result = ocr.ocr(image, cls=True)
    except TypeError:
        result = ocr.ocr(image)
    except Exception as exc:
        logger.warning("PaddleOCR inference failed: %s", exc)
        return "", 0.0
    texts: list[str] = []
    confs: list[float] = []
    if not result:
        return "", 0.0
    # handle nested list layouts
    lines = result[0] if result and isinstance(result[0], list) else result
    if lines is None:
        return "", 0.0
    for item in lines:
        if item is None:
            continue
        if isinstance(item, dict):
            rec = item.get("rec_text") or item.get("text") or ""
            conf = float(item.get("rec_score") or item.get("score") or 0)
            texts.append(str(rec))
            confs.append(conf)
            continue
        try:
            rec_info = item[1]
            texts.append(str(rec_info[0]))
            confs.append(float(rec_info[1]))
        except Exception:
            continue
    if not texts:
        return "", 0.0
    return " ".join(texts), float(sum(confs) / len(confs))


def _digit_templates() -> dict[str, np.ndarray]:
    temps = {}
    for d in "0123456789":
        canvas = np.zeros((36, 24), np.uint8)
        cv2.putText(canvas, d, (2, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 255, 2, cv2.LINE_AA)
        temps[d] = canvas
    return temps


_TEMPS = None


def _ocr_digits_template(image: np.ndarray) -> tuple[str, float]:
    """Crude local digit reader used when Paddle is absent (numeric fields)."""
    global _TEMPS
    if _TEMPS is None:
        _TEMPS = _digit_templates()
    g = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (max(80, g.shape[1]), 36), interpolation=cv2.INTER_LINEAR)
    _, bw = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if bw.mean() > 127:
        bw = 255 - bw
    # split connected components left-to-right
    num, labels, stats, _ = cv2.connectedComponentsWithStats((bw > 0).astype(np.uint8), 8)
    boxes = []
    for i in range(1, num):
        x, y, w, h, area = stats[i]
        if area < 12 or h < 8:
            continue
        boxes.append((x, y, w, h))
    boxes.sort(key=lambda b: b[0])
    if not boxes:
        return "", 0.0
    out = []
    scores = []
    for x, y, w, h in boxes:
        roi = cv2.resize(bw[y : y + h, x : x + w], (24, 36))
        best_d, best_s = "?", -1.0
        for d, t in _TEMPS.items():
            res = cv2.matchTemplate(roi, t, cv2.TM_CCOEFF_NORMED)
            s = float(res.max())
            if s > best_s:
                best_s, best_d = s, d
        if best_s > 0.25:
            out.append(best_d)
            scores.append(best_s)
    if not out:
        return "", 0.0
    return "".join(out), float(sum(scores) / len(scores))


def run_ocr(
    image: np.ndarray,
    field: str,
    variant: str,
    prefer_numeric: bool = False,
) -> OCRCandidate:
    raw_p, conf_p = _ocr_paddle(image)
    engine = "paddleocr" if raw_p else "none"
    raw = raw_p
    conf = conf_p
    if (not raw or prefer_numeric) and prefer_numeric:
        raw_d, conf_d = _ocr_digits_template(image)
        if raw_d and (not raw or prefer_numeric):
            # keep paddle if it already looks like a valid digit string
            if not raw or (prefer_numeric and len(digits_only(raw_d)) > len(digits_only(raw))):
                raw, conf, engine = raw_d, conf_d, "digit_template"
    if not raw:
        engine = "none"
    norm = digits_only(raw) if prefer_numeric else normalize_arabic(raw)
    if field == "national_id":
        logger.debug("NID OCR %s via %s", mask_nid(norm), engine)
    return OCRCandidate(
        raw=raw,
        normalized=norm,
        engine=engine,
        preprocessing_variant=variant,
        ocr_confidence=conf,
    )
