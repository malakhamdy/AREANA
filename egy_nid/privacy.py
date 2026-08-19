"""Mask sensitive identifiers in logs and debug dumps."""

from __future__ import annotations

import re

_NID_RE = re.compile(r"\d{14}")


def mask_nid(value: str | None) -> str:
    if not value:
        return ""
    digits = re.sub(r"\D", "", value)
    if len(digits) < 6:
        return "****"
    return f"{digits[:4]}{'*' * (len(digits) - 6)}{digits[-2:]}"


def mask_text(text: str) -> str:
    return _NID_RE.sub(lambda m: mask_nid(m.group(0)), text)
