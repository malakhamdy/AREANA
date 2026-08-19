# Egyptian National ID — Arabic-first document understanding

Production-oriented **local** pipeline for Egyptian national ID cards.

This is **not** a generic OCR demo. The system:

1. preserves the original photograph
2. letterboxes into a processing canvas (no independent X/Y stretch)
3. detects the physical card
4. rectifies it into a **canonical card**
5. classifies front / back from visual evidence
6. localizes fields in **normalized canonical coordinates**
7. preprocesses **each field independently**
8. runs **Arabic-first** OCR (PaddleOCR when installed)
9. validates the 14-digit NID structure
10. cross-checks printed DOB / governorate / gender against NID-derived values
11. distinguishes **EXTRACTED** vs **VALIDATED** vs **VERIFIED** vs **CROSS_VALIDATED**
12. never silently invents or “corrects” identity data

Arabic remains the canonical language. English in the UI is derived chrome only.

## Run locally

```bash
python3 -m pip install -r requirements.txt
# optional, when the environment can host it:
# python3 -m pip install paddlepaddle paddleocr
streamlit run app.py --server.address 0.0.0.0
```

Use the sidebar **synthetic demo** (no real IDs) or upload front/back photographs.

## Tests

```bash
python3 -m pytest -q
```

## Privacy

Do not commit real ID images. Debug logs mask NID numbers (`7704********77`).

## Architecture

See `egy_nid/pipeline.py`. Localization is always in `canonical_card` space, not the arbitrary upload resolution.
