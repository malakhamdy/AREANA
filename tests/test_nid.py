from egy_nid.ocr.normalize_ar import digits_only, normalize_arabic
from egy_nid.privacy import mask_nid
from egy_nid.types import NIDErrorCode
from egy_nid.validate.nid import compute_checksum_digit, make_valid_nid, validate_nid


def test_valid_nid():
    nid = make_valid_nid("2", 99, 4, 17, "01", "1235")
    v = validate_nid(nid)
    assert v.valid
    assert v.dob_iso == "1999-04-17"
    assert v.governorate_ar == "القاهرة"
    assert v.gender_ar == "ذكر"


def test_arabic_digits():
    nid = make_valid_nid("3", 1, 1, 1, "21", "0001")
    arabic = nid.translate(str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩"))
    v = validate_nid(arabic)
    assert v.valid
    assert v.dob_iso == "2001-01-01"
    assert v.governorate_code == "21"


def test_invalid_month():
    body = "2991317011235"
    nid = body + compute_checksum_digit(body)
    v = validate_nid(nid)
    assert v.code == NIDErrorCode.INVALID_DATE


def test_invalid_day():
    body = "2990231011235"
    nid = body + compute_checksum_digit(body)
    v = validate_nid(nid)
    assert v.code == NIDErrorCode.INVALID_DATE


def test_invalid_governorate():
    body = "2990417991235"
    nid = body + compute_checksum_digit(body)
    v = validate_nid(nid)
    assert v.code == NIDErrorCode.INVALID_GOVERNORATE


def test_invalid_checksum():
    nid = make_valid_nid("2", 99, 4, 17, "01", "1235")
    bad = nid[:-1] + ("0" if nid[-1] != "0" else "1")
    v = validate_nid(bad)
    assert v.code == NIDErrorCode.INVALID_CHECKSUM


def test_wrong_length():
    v = validate_nid("12345")
    assert v.code == NIDErrorCode.INVALID_FORMAT


def test_mixed_digits():
    nid = make_valid_nid("2", 85, 12, 1, "02", "2222")
    mixed = nid[:4] + "١٢" + nid[6:]
    # after normalize should still parse if remaining western
    assert len(digits_only(normalize_arabic(mixed))) == 14


def test_mask_nid():
    nid = make_valid_nid("2", 99, 4, 17, "01", "1235")
    m = mask_nid(nid)
    assert nid[:4] in m
    assert "*" in m
    assert nid[4:-2] not in m
