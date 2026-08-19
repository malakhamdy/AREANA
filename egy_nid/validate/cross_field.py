"""Cross-field consistency. Conflicts are exposed, never silently resolved."""

from __future__ import annotations

from typing import Any

from egy_nid.types import FieldResult, FieldStatus


def _norm_date(value: str | None) -> str | None:
    if not value:
        return None
    v = value.strip().replace("/", "-").replace(".", "-")
    parts = [p for p in v.split("-") if p]
    if len(parts) == 3:
        # support DD-MM-YYYY and YYYY-MM-DD
        if len(parts[0]) == 4:
            y, m, d = parts
        else:
            d, m, y = parts
        try:
            return f"{int(y):04d}-{int(m):02d}-{int(d):02d}"
        except ValueError:
            return v
    return v


def cross_validate(fields: dict[str, FieldResult], derived: dict[str, Any]) -> dict[str, Any]:
    checks: list[dict] = []
    matches: list[str] = []
    mismatches: list[str] = []
    warnings: list[str] = []

    printed_dob = fields.get("date_of_birth")
    nid_dob = (derived.get("nid") or {}).get("dob_iso")
    if printed_dob and printed_dob.normalized and nid_dob:
        a = _norm_date(printed_dob.normalized)
        b = _norm_date(nid_dob)
        ok = a == b
        checks.append({"name": "dob_printed_vs_nid", "printed": a, "nid": b, "match": ok})
        if ok:
            matches.append("dob_printed_vs_nid")
            printed_dob.verification["dob_cross"] = "CROSS_VALIDATED"
            printed_dob.status = FieldStatus.CROSS_VALIDATED
            printed_dob.cross_source_confidence = 1.0
            printed_dob.sources = list({*printed_dob.sources, "printed_ocr", "nid_derived"})
        else:
            mismatches.append("DOB_MISMATCH")
            printed_dob.verification["dob_cross"] = "DOB_MISMATCH"
            printed_dob.status = FieldStatus.CONFLICT
            printed_dob.notes.append("Printed DOB disagrees with NID-derived DOB")

    printed_gov = fields.get("birth_governorate")
    nid_gov = (derived.get("nid") or {}).get("governorate_ar")
    if printed_gov and printed_gov.normalized and nid_gov:
        ok = nid_gov in printed_gov.normalized or printed_gov.normalized in nid_gov
        checks.append(
            {
                "name": "governorate_printed_vs_nid",
                "printed": printed_gov.normalized,
                "nid": nid_gov,
                "match": ok,
            }
        )
        if ok:
            matches.append("governorate_printed_vs_nid")
        else:
            mismatches.append("GOVERNORATE_MISMATCH")
            printed_gov.status = FieldStatus.CONFLICT
            printed_gov.notes.append("Printed birth governorate disagrees with NID code")

    printed_g = fields.get("gender")
    nid_g = (derived.get("nid") or {}).get("gender_ar")
    if printed_g and printed_g.normalized and nid_g:
        ok = nid_g in printed_g.normalized or printed_g.normalized in nid_g
        checks.append({"name": "gender_printed_vs_nid", "printed": printed_g.normalized, "nid": nid_g, "match": ok})
        if ok:
            matches.append("gender_printed_vs_nid")
        else:
            mismatches.append("GENDER_MISMATCH")
            printed_g.status = FieldStatus.CONFLICT
            printed_g.notes.append("Printed gender disagrees with NID serial parity")

    return {
        "checks": checks,
        "matches": matches,
        "mismatches": mismatches,
        "warnings": warnings,
        "overall_consistent": not mismatches,
    }
