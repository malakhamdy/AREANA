"""Normalized field templates (fractions of canonical card).

Coordinates are scale-invariant: x/w, y/h of the rectified card.
These are starting regions, refined by OCR/semantic anchors.
"""

from __future__ import annotations

from dataclasses import dataclass

from egy_nid.types import BBox, CoordinateSpace, Side


@dataclass(frozen=True)
class FieldSpec:
    name: str
    nx: float
    ny: float
    nw: float
    nh: float
    kind: str  # nid, arabic, numeric, barcode, photo
    required: bool = False

    def to_bbox(self, width: int, height: int) -> BBox:
        return BBox(
            self.nx * width,
            self.ny * height,
            self.nw * width,
            self.nh * height,
            CoordinateSpace.CANONICAL_CARD,
        )


@dataclass(frozen=True)
class Template:
    template_id: str
    side: Side
    fields: tuple[FieldSpec, ...]


# Typical modern Egyptian NID front (portrait on the left)
FRONT_V1 = Template(
    "eg_nid_front_v1",
    Side.FRONT,
    (
        FieldSpec("photo", 0.03, 0.18, 0.26, 0.58, "photo"),
        FieldSpec("name", 0.32, 0.16, 0.64, 0.16, "arabic", True),
        FieldSpec("address", 0.32, 0.34, 0.64, 0.22, "arabic"),
        FieldSpec("date_of_birth", 0.32, 0.58, 0.28, 0.10, "numeric"),
        FieldSpec("gender", 0.62, 0.58, 0.16, 0.10, "arabic"),
        FieldSpec("birth_governorate", 0.78, 0.58, 0.18, 0.10, "arabic"),
        FieldSpec("national_id", 0.22, 0.78, 0.56, 0.14, "nid", True),
    ),
)

# Back: barcode / PDF417 typically lower half; extra civil fields upper
BACK_V1 = Template(
    "eg_nid_back_v1",
    Side.BACK,
    (
        FieldSpec("profession", 0.08, 0.10, 0.84, 0.12, "arabic"),
        FieldSpec("marital_status", 0.08, 0.24, 0.40, 0.10, "arabic"),
        FieldSpec("religion", 0.52, 0.24, 0.40, 0.10, "arabic"),
        FieldSpec("issue_date", 0.08, 0.36, 0.40, 0.10, "numeric"),
        FieldSpec("expiry_date", 0.52, 0.36, 0.40, 0.10, "numeric"),
        FieldSpec("barcode", 0.08, 0.52, 0.84, 0.40, "barcode"),
    ),
)

REGISTRY: dict[str, Template] = {
    FRONT_V1.template_id: FRONT_V1,
    BACK_V1.template_id: BACK_V1,
}


def templates_for(side: Side) -> list[Template]:
    return [t for t in REGISTRY.values() if t.side == side]
