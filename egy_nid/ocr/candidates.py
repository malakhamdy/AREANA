"""Multi-pass OCR candidate generation and ranking."""

from __future__ import annotations

from collections import Counter

from egy_nid.ocr.normalize_ar import digits_only
from egy_nid.types import OCRCandidate
from egy_nid.validate.nid import validate_nid


def rank_candidates(field: str, cands: list[OCRCandidate]) -> tuple[OCRCandidate | None, str]:
    """Return best candidate or None if they conflict without a resolver."""
    usable = [c for c in cands if c.normalized]
    if not usable:
        return None, "no_text"
    if field == "national_id":
        valid = [c for c in usable if validate_nid(c.normalized).valid]
        if len(valid) == 1:
            return valid[0], "nid_valid"
        if len(valid) > 1:
            norms = {c.normalized for c in valid}
            if len(norms) == 1:
                return valid[0], "nid_valid_agree"
            return None, "nid_conflict"
        # none valid — do not pick the slightly higher OCR score as truth
        norms = {digits_only(c.normalized) for c in usable}
        if len(norms) == 1:
            return usable[0], "agree_unvalidated"
        return None, "nid_unvalidated_conflict"

    norms = [c.normalized for c in usable]
    counts = Counter(norms)
    top, n = counts.most_common(1)[0]
    if n >= 2:
        return next(c for c in usable if c.normalized == top), "majority"
    if len(counts) > 1:
        return None, "disagreement"
    return usable[0], "single"
