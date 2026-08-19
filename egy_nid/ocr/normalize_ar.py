"""Arabic-first text normalization. Never overwrites raw OCR."""

from __future__ import annotations

import re
import unicodedata

ARABIC_INDIC = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
EASTERN_ARABIC = str.maketrans("۰۱۲۳۴۵۶۷۸۹", "0123456789")

# Common OCR punctuation / tatweel noise
_NOISE = re.compile(r"[ـ_\|\\/•·]+")
_WS = re.compile(r"\s+")


def normalize_arabic(raw: str | None) -> str:
    if not raw:
        return ""
    text = unicodedata.normalize("NFC", raw)
    text = text.translate(ARABIC_INDIC).translate(EASTERN_ARABIC)
    text = _NOISE.sub(" ", text)
    text = _WS.sub(" ", text).strip()
    return text


def digits_only(raw: str | None) -> str:
    return re.sub(r"\D", "", normalize_arabic(raw))


def looks_arabic(text: str) -> bool:
    return any("\u0600" <= ch <= "\u06FF" for ch in text)
