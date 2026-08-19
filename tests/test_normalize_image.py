import numpy as np

from egy_nid.config import PROCESSING_MAX_SIDE
from egy_nid.image.normalize import letterbox


def _run(h, w):
    img = np.zeros((h, w, 3), np.uint8)
    canvas, meta = letterbox(img)
    assert canvas.shape[0] == canvas.shape[1] == PROCESSING_MAX_SIDE
    assert meta.original_width == w and meta.original_height == h
    assert abs((meta.scale * max(h, w)) - min(max(h, w), PROCESSING_MAX_SIDE)) < 2 or meta.scale == 1.0
    # no independent stretch
    if h != w:
        assert meta.padding_x > 0 or meta.padding_y > 0
    return meta


def test_various_resolutions():
    for h, w in [(480, 640), (720, 1280), (1080, 1920), (4032, 3024), (300, 900)]:
        _run(h, w)


def test_does_not_stretch():
    img = np.zeros((100, 400, 3), np.uint8)
    canvas, meta = letterbox(img, max_side=200)
    # content height after scale
    assert meta.scale == 200 / 400
    assert meta.padding_y > 0
    assert meta.padding_x == 0
