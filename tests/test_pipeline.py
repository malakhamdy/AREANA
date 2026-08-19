import cv2
import numpy as np

from egy_nid.fixtures import place_card_in_scene, render_back_card, render_front_card
from egy_nid.pipeline import EgyptianNIDPipeline
from egy_nid.types import Side
from egy_nid.validate.cross_field import _norm_date, cross_validate
from egy_nid.types import FieldResult, FieldStatus


def test_front_back_and_low_quality():
    pipe = EgyptianNIDPipeline()
    front = place_card_in_scene(render_front_card(), (1280, 720), scale=0.6, margin=50)
    back = place_card_in_scene(render_back_card(), (1280, 720), scale=0.6, margin=50)
    rf = pipe.process(front)
    rb = pipe.process(back)
    assert rf.side in (Side.FRONT, Side.UNKNOWN)
    assert rb.side in (Side.BACK, Side.UNKNOWN)
    assert "national_id" in rf.fields
    assert "barcode" in rb.fields or "profession" in rb.fields

    tiny = cv2.resize(front, (80, 50))
    rq = pipe.process(tiny)
    assert rq.image_quality["issues"]


def test_dob_mismatch_exposed():
    printed = FieldResult(field="date_of_birth", normalized="2000-01-01", status=FieldStatus.EXTRACTED)
    fields = {"date_of_birth": printed}
    derived = {"nid": {"dob_iso": "1999-04-17"}}
    cross = cross_validate(fields, derived)
    assert "DOB_MISMATCH" in cross["mismatches"]
    assert printed.status == FieldStatus.CONFLICT


def test_dob_match_cross_validated():
    printed = FieldResult(field="date_of_birth", normalized="17-04-1999", status=FieldStatus.EXTRACTED)
    fields = {"date_of_birth": printed}
    derived = {"nid": {"dob_iso": "1999-04-17"}}
    cross = cross_validate(fields, derived)
    assert "dob_printed_vs_nid" in cross["matches"]
    assert printed.status == FieldStatus.CROSS_VALIDATED
    assert _norm_date("17-04-1999") == "1999-04-17"


def test_does_not_crash_on_noise():
    pipe = EgyptianNIDPipeline()
    noise = np.random.default_rng(0).integers(0, 255, (400, 600, 3), dtype=np.uint8)
    r = pipe.process(noise)
    assert isinstance(r.fields, dict)
