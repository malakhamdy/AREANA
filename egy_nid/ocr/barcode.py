"""Barcode / PDF417 decoding is separate from OCR."""

from __future__ import annotations

import numpy as np


def decode_barcode(crop: np.ndarray) -> dict:
    try:
        from pyzbar.pyzbar import decode
    except Exception:
        return {"state": "barcode_not_decoded", "payload": None, "reason": "pyzbar_unavailable"}
    try:
        hits = decode(crop)
    except Exception as exc:
        return {"state": "barcode_not_decoded", "payload": None, "reason": str(exc)}
    if not hits:
        return {"state": "barcode_detected", "payload": None, "reason": "no_symbols"}
    # do not invent fields from payload
    payloads = []
    for h in hits:
        try:
            payloads.append(h.data.decode("utf-8", errors="replace"))
        except Exception:
            payloads.append(repr(h.data))
    return {"state": "barcode_decoded", "payload": payloads, "types": [str(h.type) for h in hits]}
