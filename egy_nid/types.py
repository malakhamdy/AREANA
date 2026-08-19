"""Typed result schema with explicit coordinate spaces and provenance."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any


class CoordinateSpace(str, Enum):
    ORIGINAL = "original_image"
    PROCESSING = "processing_canvas"
    CANONICAL_CARD = "canonical_card"
    FIELD_CROP = "field_crop"


class Side(str, Enum):
    FRONT = "front"
    BACK = "back"
    UNKNOWN = "unknown"


class FieldStatus(str, Enum):
    MISSING = "MISSING"
    EXTRACTED = "EXTRACTED"
    LOW_CONFIDENCE = "LOW_CONFIDENCE"
    VALIDATED = "VALIDATED"
    VERIFIED = "VERIFIED"
    CROSS_VALIDATED = "CROSS_VALIDATED"
    CONFLICT = "CONFLICT"


class NIDErrorCode(str, Enum):
    VALID = "VALID"
    INVALID_FORMAT = "INVALID_FORMAT"
    INVALID_DATE = "INVALID_DATE"
    INVALID_GOVERNORATE = "INVALID_GOVERNORATE"
    INVALID_CHECKSUM = "INVALID_CHECKSUM"
    INVALID_STRUCTURE = "INVALID_STRUCTURE"


@dataclass
class BBox:
    x: float
    y: float
    w: float
    h: float
    coordinate_space: CoordinateSpace = CoordinateSpace.CANONICAL_CARD

    def as_xyxy(self) -> tuple[float, float, float, float]:
        return self.x, self.y, self.x + self.w, self.y + self.h

    def as_list(self) -> list[float]:
        return [self.x, self.y, self.w, self.h]

    def normalized(self, width: float, height: float) -> "BBox":
        return BBox(
            self.x / width,
            self.y / height,
            self.w / width,
            self.h / height,
            self.coordinate_space,
        )


@dataclass
class TransformMeta:
    original_width: int
    original_height: int
    processing_width: int
    processing_height: int
    scale: float
    padding_x: int
    padding_y: int


@dataclass
class OCRCandidate:
    raw: str
    normalized: str
    engine: str
    preprocessing_variant: str
    ocr_confidence: float
    extras: dict[str, Any] = field(default_factory=dict)


@dataclass
class FieldResult:
    field: str
    raw: str | None = None
    normalized: str | None = None
    bbox: BBox | None = None
    coordinate_space: CoordinateSpace = CoordinateSpace.CANONICAL_CARD
    ocr_engine: str | None = None
    preprocessing_variant: str | None = None
    ocr_confidence: float = 0.0
    localization_confidence: float = 0.0
    validation_confidence: float = 0.0
    cross_source_confidence: float = 0.0
    final_confidence: float = 0.0
    validation: dict[str, Any] = field(default_factory=dict)
    verification: dict[str, Any] = field(default_factory=dict)
    sources: list[str] = field(default_factory=list)
    candidates: list[OCRCandidate] = field(default_factory=list)
    status: FieldStatus = FieldStatus.MISSING
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["status"] = self.status.value
        d["coordinate_space"] = self.coordinate_space.value
        if self.bbox:
            d["bbox"] = self.bbox.as_list()
            d["coordinate_space"] = self.bbox.coordinate_space.value
        d["candidates"] = [
            {
                "raw": c.raw,
                "normalized": c.normalized,
                "engine": c.engine,
                "preprocessing_variant": c.preprocessing_variant,
                "ocr_confidence": c.ocr_confidence,
            }
            for c in self.candidates
        ]
        return d


@dataclass
class PipelineResult:
    is_egyptian_id: bool
    side: Side
    side_confidence: float
    card_detection_confidence: float
    template: str | None
    image_quality: dict[str, Any]
    fields: dict[str, FieldResult]
    derived: dict[str, Any]
    cross_field_validation: dict[str, Any]
    debug: dict[str, Any]
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "document": {
                "is_egyptian_id": self.is_egyptian_id,
                "side": self.side.value,
                "side_confidence": self.side_confidence,
                "card_detection_confidence": self.card_detection_confidence,
                "template": self.template,
                "image_quality": self.image_quality,
            },
            "fields": {k: v.to_dict() for k, v in self.fields.items()},
            "derived": self.derived,
            "cross_field_validation": self.cross_field_validation,
            "debug": self.debug,
            "errors": self.errors,
        }
