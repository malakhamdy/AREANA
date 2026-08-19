"""Canonical geometry and processing constants."""

from __future__ import annotations

# Physical ID aspect is close to ISO ID-1 (85.60 × 53.98 mm)
CANONICAL_CARD_WIDTH = 856
CANONICAL_CARD_HEIGHT = 540

PROCESSING_MAX_SIDE = 1600

FIELD_CROP_MIN_HEIGHT = 24
FIELD_CROP_MIN_WIDTH = 40

NID_LENGTH = 14

# Century digit → century start year
CENTURY_MAP = {"2": 1900, "3": 2000}

# Official birth-governorate codes encoded in the NID (not current residence)
GOVERNORATES: dict[str, str] = {
    "01": "القاهرة",
    "02": "الإسكندرية",
    "03": "بورسعيد",
    "04": "السويس",
    "11": "دمياط",
    "12": "الدقهلية",
    "13": "الشرقية",
    "14": "القليوبية",
    "15": "كفر الشيخ",
    "16": "الغربية",
    "17": "المنوفية",
    "18": "البحيرة",
    "19": "الإسماعيلية",
    "21": "الجيزة",
    "22": "بني سويف",
    "23": "الفيوم",
    "24": "المنيا",
    "25": "أسيوط",
    "26": "سوهاج",
    "27": "قنا",
    "28": "أسوان",
    "29": "الأقصر",
    "31": "البحر الأحمر",
    "32": "الوادي الجديد",
    "33": "مطروح",
    "34": "شمال سيناء",
    "35": "جنوب سيناء",
    "88": "خارج الجمهورية",
}

# Serial parity: odd = male, even = female (widely documented Egyptian NID rule)
GENDER_FROM_SERIAL_ODD = "ذكر"
GENDER_FROM_SERIAL_EVEN = "أنثى"
