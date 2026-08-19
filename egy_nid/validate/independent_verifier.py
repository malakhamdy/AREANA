"""Independent verification layer: EXTRACTED ≠ VERIFIED."""

from __future__ import annotations

from typing import Any

from egy_nid.types import FieldResult, FieldStatus
from egy_nid.validate.nid import validate_nid


def verify_fields(fields: dict[str, FieldResult], derived: dict[str, Any]) -> None:
    nid = fields.get("national_id")
    if nid and nid.normalized:
        val = validate_nid(nid.normalized)
        nid.validation = val.to_dict()
        nid.validation_confidence = 1.0 if val.valid else 0.0
        evidence = ["printed_ocr"]
        if val.valid:
            evidence.append("nid_structural")
            if len({c.normalized for c in nid.candidates if c.normalized}) == 1 and len(nid.candidates) >= 2:
                evidence.append("second_pass_agree")
                nid.status = FieldStatus.VERIFIED
            else:
                nid.status = FieldStatus.VALIDATED
        elif nid.status != FieldStatus.CONFLICT:
            nid.status = FieldStatus.LOW_CONFIDENCE if nid.normalized else FieldStatus.MISSING
        nid.verification = {
            "status": nid.status.value,
            "evidence": evidence,
            "extracted_not_verified": nid.status
            in (FieldStatus.EXTRACTED, FieldStatus.LOW_CONFIDENCE, FieldStatus.MISSING),
        }
        derived["nid"] = val.to_dict()
        derived["birth_governorate"] = {
            "code": val.governorate_code,
            "arabic": val.governorate_ar,
            "note": "NID encodes birth governorate, not current residence",
        }
        derived["gender"] = {
            "arabic": val.gender_ar,
            "rule": "serial last digit odd=ذكر even=أنثى (documented encoding)",
        }

    name = fields.get("name")
    if name and name.normalized:
        if name.status == FieldStatus.MISSING:
            name.status = FieldStatus.EXTRACTED
        name.verification = {
            "status": name.status.value,
            "note": "Names are not dictionary-validated; no silent substitution",
        }

    for key, fr in fields.items():
        if fr.status == FieldStatus.MISSING and fr.normalized:
            fr.status = FieldStatus.EXTRACTED
        # never treat OCR confidence as verification
        fr.final_confidence = min(
            1.0,
            0.25 * fr.ocr_confidence
            + 0.25 * fr.localization_confidence
            + 0.25 * fr.validation_confidence
            + 0.25 * fr.cross_source_confidence,
        )
        if fr.ocr_confidence > 0.9 and fr.validation and fr.validation.get("valid") is False:
            fr.notes.append("High OCR confidence but validation failed — not verified")
