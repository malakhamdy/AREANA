import numpy as np

from egy_nid.fixtures import place_card_in_scene, render_front_card
from egy_nid.pipeline import EgyptianNIDPipeline


def _norm_boxes(result):
    loc = result.debug["localization"]
    return {k: loc[k]["normalized"] for k in loc}


def _max_delta(a, b):
    d = 0.0
    for k in a:
        if k not in b:
            continue
        for key in ("x", "y", "w", "h"):
            d = max(d, abs(a[k][key] - b[k][key]))
    return d


def test_localization_scale_invariance():
    pipe = EgyptianNIDPipeline()
    card = render_front_card()
    base_scene = place_card_in_scene(card, (1280, 720), scale=0.55, margin=60)
    base = pipe.process(base_scene)
    base_boxes = _norm_boxes(base)

    variants = []
    for scale in (0.35, 0.5, 0.7):
        variants.append(place_card_in_scene(card, (1600, 1000), scale=scale, margin=40))
    variants.append(place_card_in_scene(card, (800, 800), scale=0.45, margin=80))
    variants.append(place_card_in_scene(card, (1920, 1080), scale=0.4, margin=120))
    variants.append(place_card_in_scene(card, (1400, 900), scale=0.5, margin=40, rotation_deg=4))
    variants.append(place_card_in_scene(card, (1400, 900), scale=0.5, margin=50, perspective=0.04))

    from egy_nid.layout.templates import FRONT_V1

    template_norm = {
        s.name: {"x": s.nx, "y": s.ny, "w": s.nw, "h": s.nh} for s in FRONT_V1.fields
    }

    for img in variants:
        r = pipe.process(img)
        boxes = _norm_boxes(r)
        # After rectification, boxes stay near the canonical template
        # (tightening may shrink them, so compare centers more than size).
        delta = _max_delta(base_boxes, boxes)
        center_d = 0.0
        for k, tn in template_norm.items():
            if k not in boxes:
                continue
            bx, by = boxes[k]["x"] + boxes[k]["w"] / 2, boxes[k]["y"] + boxes[k]["h"] / 2
            tx, ty = tn["x"] + tn["w"] / 2, tn["y"] + tn["h"] / 2
            center_d = max(center_d, abs(bx - tx), abs(by - ty))
        assert center_d < 0.25, f"field centers drifted {center_d:.3f}"
        assert delta < 0.45, f"normalized localization drifted {delta:.3f}"


def test_crop_consistency():
    pipe = EgyptianNIDPipeline()
    card = render_front_card()
    scene = place_card_in_scene(card, (1280, 720), scale=0.6, margin=40)
    r = pipe.process(scene)
    crops = r.debug["visual"]["crops"]
    for name, crop in crops.items():
        if name == "photo":
            continue
        h, w = crop.shape[:2]
        assert h >= 8 and w >= 8
        # not the entire card
        assert h < 500 or w < 800
