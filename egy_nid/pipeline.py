"""End-to-end Egyptian NID understanding pipeline."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from egy_nid.image.card_detect import detect_card, draw_card
from egy_nid.image.normalize import letterbox
from egy_nid.image.quality import assess_crop, assess_image
from egy_nid.image.rectify import rectify_card
from egy_nid.layout.localize import crop_field, localize_fields
from egy_nid.layout.side import classify_side
from egy_nid.layout.templates import BACK_V1, FRONT_V1
from egy_nid.ocr.barcode import decode_barcode
from egy_nid.ocr.candidates import rank_candidates
from egy_nid.ocr.engine import get_registry, run_ocr
from egy_nid.preprocess.fields import preprocess_field
from egy_nid.types import FieldResult, FieldStatus, PipelineResult, Side
from egy_nid.validate.cross_field import cross_validate
from egy_nid.validate.independent_verifier import verify_fields


class EgyptianNIDPipeline:
    def __init__(self) -> None:
        get_registry().warmup()

    def process(self, image: np.ndarray, assume_side: Side | None = None) -> PipelineResult:
        original = image.copy()
        errors: list[str] = []
        debug: dict[str, Any] = {"transformations": {}, "localization": {}, "preprocessing": {}, "ocr_candidates": {}}

        quality = assess_image(original)
        processing, tmeta = letterbox(original)
        debug["transformations"] = {
            "original_width": tmeta.original_width,
            "original_height": tmeta.original_height,
            "processing_width": tmeta.processing_width,
            "processing_height": tmeta.processing_height,
            "scale": tmeta.scale,
            "padding_x": tmeta.padding_x,
            "padding_y": tmeta.padding_y,
        }

        det = detect_card(processing)
        corners = det["corners"]
        card_conf = det["confidence"]
        rect = rectify_card(processing, corners)
        canonical = rect["canonical"]

        if assume_side in (Side.FRONT, Side.BACK):
            side, side_conf, side_cues = assume_side, 1.0, {"assumed": True}
        else:
            side, side_conf, side_cues = classify_side(canonical)
        debug["side_cues"] = side_cues

        if side == Side.BACK:
            template = BACK_V1
        else:
            # unknown defaults to front layout but flagged
            template = FRONT_V1
        template_conf = side_conf if side != Side.UNKNOWN else 0.4

        loc = localize_fields(canonical, template)
        debug["localization"] = {k: {**v, "bbox": v["bbox"].as_list()} for k, v in loc.items()}

        fields: dict[str, FieldResult] = {}
        crops: dict[str, np.ndarray] = {}
        preprocessed_vis: dict[str, list[tuple[str, np.ndarray]]] = {}

        for name, info in loc.items():
            if info["kind"] == "photo":
                crops[name] = crop_field(canonical, info["bbox"])
                continue
            crop = crop_field(canonical, info["bbox"])
            crops[name] = crop
            cq = assess_crop(crop)
            fr = FieldResult(
                field=name,
                bbox=info["bbox"],
                localization_confidence=info["localization_confidence"],
            )
            if not cq.get("usable", True):
                fr.notes.append("Field crop quality insufficient")
                if "blur" in cq.get("issues", []):
                    fr.notes.append("The card was detected, but this region is too blurred for reliable extraction.")
                fr.status = FieldStatus.LOW_CONFIDENCE
                fields[name] = fr
                # still try OCR

            if name == "barcode":
                bar = decode_barcode(crop)
                fr.raw = None
                fr.normalized = None
                fr.verification = bar
                fr.status = FieldStatus.EXTRACTED if bar.get("state") == "barcode_decoded" else FieldStatus.MISSING
                if bar.get("state") == "barcode_decoded":
                    fr.raw = "|".join(bar.get("payload") or [])
                    fr.normalized = fr.raw
                    fr.sources = ["barcode"]
                fields[name] = fr
                continue

            variants = preprocess_field(name, crop)
            preprocessed_vis[name] = variants
            prefer_num = name in {"national_id", "date_of_birth", "issue_date", "expiry_date"}
            cands = []
            for vname, vim in variants:
                try:
                    cands.append(run_ocr(vim, name, vname, prefer_numeric=prefer_num))
                except Exception as exc:
                    errors.append(f"ocr:{name}:{vname}:{exc}")
            debug["ocr_candidates"][name] = [
                {
                    "raw": c.raw,
                    "normalized": c.normalized,
                    "engine": c.engine,
                    "variant": c.preprocessing_variant,
                    "ocr_confidence": c.ocr_confidence,
                }
                for c in cands
            ]
            debug["preprocessing"][name] = [v for v, _ in variants]
            chosen, reason = rank_candidates(name, cands)
            fr.candidates = cands
            if chosen is None:
                fr.status = FieldStatus.LOW_CONFIDENCE if any(c.normalized for c in cands) else FieldStatus.MISSING
                fr.notes.append(f"candidate ranking: {reason}")
                # preserve candidates, do not invent a winner
                if reason == "disagreement" or "conflict" in reason:
                    fr.status = FieldStatus.LOW_CONFIDENCE
            else:
                fr.raw = chosen.raw
                fr.normalized = chosen.normalized
                fr.ocr_engine = chosen.engine
                fr.preprocessing_variant = chosen.preprocessing_variant
                fr.ocr_confidence = chosen.ocr_confidence
                fr.sources = ["printed_ocr"]
                fr.status = FieldStatus.EXTRACTED
                fr.notes.append(f"ranked_by:{reason}")
            fields[name] = fr

        derived: dict[str, Any] = {}
        try:
            verify_fields(fields, derived)
        except Exception as exc:
            errors.append(f"verify:{exc}")
        try:
            cross = cross_validate(fields, derived)
        except Exception as exc:
            errors.append(f"cross:{exc}")
            cross = {"checks": [], "matches": [], "mismatches": [], "warnings": [str(exc)]}

        is_id = card_conf > 0.25 and (bool(fields.get("national_id") and fields["national_id"].normalized) or side != Side.UNKNOWN)

        debug["visual"] = {
            "original": original,
            "processing": processing,
            "card_overlay": draw_card(processing, corners),
            "canonical": canonical,
            "crops": crops,
            "preprocessed": preprocessed_vis,
        }
        debug["corners"] = corners.tolist()
        debug["template_confidence"] = template_conf

        return PipelineResult(
            is_egyptian_id=is_id,
            side=side,
            side_confidence=side_conf,
            card_detection_confidence=card_conf,
            template=template.template_id if template_conf >= 0.5 else template.template_id + ":uncertain",
            image_quality=quality,
            fields=fields,
            derived=derived,
            cross_field_validation=cross,
            debug=debug,
            errors=errors,
        )


def read_image(path: str) -> np.ndarray:
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return img
