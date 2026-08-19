"""Egyptian National ID structural validation.

Checksum uses the weighted-modulo-11 rule implemented by this project.
It is not accepted merely for being 14 digits.
"""

from __future__ import annotations

from calendar import monthrange
from dataclasses import dataclass, field

from egy_nid.config import CENTURY_MAP, GOVERNORATES, NID_LENGTH
from egy_nid.ocr.normalize_ar import digits_only
from egy_nid.types import NIDErrorCode

# Project-official weights (13 body digits)
_CHECK_WEIGHTS = (2, 7, 6, 5, 4, 3, 2, 7, 6, 5, 4, 3, 2)


def compute_checksum_digit(body13: str) -> str:
    total = sum(int(d) * w for d, w in zip(body13, _CHECK_WEIGHTS))
    r = 11 - (total % 11)
    if r in (10, 11):
        return "0"
    return str(r)


@dataclass
class NIDValidation:
    code: NIDErrorCode
    errors: list[str] = field(default_factory=list)
    century: str | None = None
    year: int | None = None
    month: int | None = None
    day: int | None = None
    dob_iso: str | None = None
    governorate_code: str | None = None
    governorate_ar: str | None = None
    serial: str | None = None
    gender_ar: str | None = None
    checksum_ok: bool | None = None

    @property
    def valid(self) -> bool:
        return self.code == NIDErrorCode.VALID

    def to_dict(self) -> dict:
        return {
            "code": self.code.value,
            "valid": self.valid,
            "errors": self.errors,
            "century": self.century,
            "year": self.year,
            "month": self.month,
            "day": self.day,
            "dob_iso": self.dob_iso,
            "governorate_code": self.governorate_code,
            "governorate_ar": self.governorate_ar,
            "serial": self.serial,
            "gender_ar": self.gender_ar,
            "checksum_ok": self.checksum_ok,
        }


def validate_nid(raw: str | None) -> NIDValidation:
    digits = digits_only(raw)
    if not digits or not digits.isdigit():
        return NIDValidation(NIDErrorCode.INVALID_FORMAT, ["empty or non-numeric"])
    if len(digits) != NID_LENGTH:
        return NIDValidation(
            NIDErrorCode.INVALID_FORMAT,
            [f"expected {NID_LENGTH} digits, got {len(digits)}"],
        )

    century_d = digits[0]
    if century_d not in CENTURY_MAP:
        return NIDValidation(
            NIDErrorCode.INVALID_STRUCTURE,
            [f"unsupported century digit {century_d}"],
            century=century_d,
        )

    year = CENTURY_MAP[century_d] + int(digits[1:3])
    month = int(digits[3:5])
    day = int(digits[5:7])
    gov = digits[7:9]
    serial = digits[9:13]
    check = digits[13]

    errors: list[str] = []
    date_ok = True
    if month < 1 or month > 12:
        date_ok = False
        errors.append(f"invalid month {month:02d}")
    else:
        max_day = monthrange(year, month)[1]
        if day < 1 or day > max_day:
            date_ok = False
            errors.append(f"invalid day {day:02d} for {year}-{month:02d}")

    gov_name = GOVERNORATES.get(gov)
    if gov_name is None:
        return NIDValidation(
            NIDErrorCode.INVALID_GOVERNORATE,
            [f"unknown governorate code {gov}"],
            century=century_d,
            year=year,
            month=month,
            day=day,
            governorate_code=gov,
            serial=serial,
        )

    expected = compute_checksum_digit(digits[:13])
    checksum_ok = expected == check
    if not checksum_ok:
        errors.append("checksum mismatch")

    gender = "ذكر" if int(serial[-1]) % 2 == 1 else "أنثى"
    dob_iso = f"{year:04d}-{month:02d}-{day:02d}" if date_ok else None

    if not date_ok:
        code = NIDErrorCode.INVALID_DATE
    elif not checksum_ok:
        code = NIDErrorCode.INVALID_CHECKSUM
    else:
        code = NIDErrorCode.VALID

    return NIDValidation(
        code=code,
        errors=errors,
        century=century_d,
        year=year,
        month=month,
        day=day,
        dob_iso=dob_iso,
        governorate_code=gov,
        governorate_ar=gov_name,
        serial=serial,
        gender_ar=gender,
        checksum_ok=checksum_ok,
    )


def make_valid_nid(
    century: str,
    yy: int,
    month: int,
    day: int,
    gov: str,
    serial: str,
) -> str:
    """Build a structurally valid NID (for fixtures / tests)."""
    body = f"{century}{yy:02d}{month:02d}{day:02d}{gov}{serial}"
    return body + compute_checksum_digit(body)
