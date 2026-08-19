"""Streamlit UI — Arabic remains canonical; every processing step is visible."""

from __future__ import annotations

import numpy as np
import streamlit as st
from PIL import Image

from egy_nid.ocr.engine import detect_device, get_registry
from egy_nid.pipeline import EgyptianNIDPipeline
from egy_nid.privacy import mask_nid
from egy_nid.types import Side

st.set_page_config(page_title="Egyptian NID — Arabic-first", layout="wide")


@st.cache_resource
def load_pipeline() -> EgyptianNIDPipeline:
    get_registry().warmup()
    return EgyptianNIDPipeline()


def _bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    import cv2

    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


st.title("بطاقة الرقم القومي المصرية")
st.caption("Arabic-first OCR · canonical-card localization · validation ≠ OCR confidence")

col_u1, col_u2, col_u3 = st.columns(3)
with col_u1:
    front_file = st.file_uploader("Front image / صورة الوجه", type=["jpg", "jpeg", "png", "webp"])
with col_u2:
    back_file = st.file_uploader("Back image / صورة الظهر", type=["jpg", "jpeg", "png", "webp"])
with col_u3:
    auto_file = st.file_uploader("Single image (auto side)", type=["jpg", "jpeg", "png", "webp"])

st.sidebar.markdown(f"**Device:** `{detect_device()}`")
st.sidebar.markdown(f"**PaddleOCR:** `{get_registry().paddle_available}`")
demo = st.sidebar.checkbox("Run synthetic demo card", value=not any([front_file, back_file, auto_file]))

pipe = load_pipeline()


def run_one(arr: np.ndarray, assume: Side | None, label: str) -> None:
    result = pipe.process(arr, assume_side=assume)
    d = result.to_dict()
    doc = d["document"]
    st.subheader(label)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Card detected", f"{doc['card_detection_confidence']:.2f}")
    m2.metric("Side", f"{doc['side']} ({doc['side_confidence']:.2f})")
    m3.metric("Template", str(doc["template"]))
    m4.metric("Quality issues", ", ".join(doc["image_quality"].get("issues") or ["none"]))

    vis = result.debug.get("visual", {})
    t1, t2, t3, t4 = st.tabs(["Detection", "Canonical + fields", "Crops / preprocess", "Table + verification"])
    with t1:
        c1, c2 = st.columns(2)
        if "original" in vis:
            c1.image(_bgr_to_rgb(vis["original"]), caption="1. Original (never overwritten)")
        if "processing" in vis:
            c2.image(_bgr_to_rgb(vis["processing"]), caption="2. Processing canvas (letterbox)")
        c3, c4 = st.columns(2)
        if "card_overlay" in vis:
            c3.image(_bgr_to_rgb(vis["card_overlay"]), caption="3. Card detection")
        if "canonical" in vis:
            c4.image(_bgr_to_rgb(vis["canonical"]), caption="4–5. Perspective → canonical card")

    with t2:
        import cv2

        can = vis.get("canonical")
        if can is not None:
            overlay = can.copy()
            for name, fr in result.fields.items():
                if not fr.bbox:
                    continue
                x, y, w, h = map(int, fr.bbox.as_list())
                cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 200, 0), 2)
                cv2.putText(overlay, name, (x, max(15, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 80, 200), 1)
            st.image(_bgr_to_rgb(overlay), caption="6–7. Front/back + field localization (canonical space)")
        st.json(result.debug.get("localization", {}))

    with t3:
        crops = vis.get("crops") or {}
        for name, crop in crops.items():
            st.markdown(f"**{name}**")
            cols = st.columns(4)
            cols[0].image(_bgr_to_rgb(crop), caption="crop")
            for i, (vn, vim) in enumerate((vis.get("preprocessed") or {}).get(name, [])[:3]):
                cols[i + 1].image(_bgr_to_rgb(vim) if vim.ndim == 3 else vim, caption=vn)

    with t4:
        rows = []
        for name, fd in d["fields"].items():
            val = fd.get("normalized") or ""
            if name == "national_id":
                val = mask_nid(val)
            rows.append(
                {
                    "Field": name,
                    "Value": val,
                    "OCR": fd.get("ocr_confidence"),
                    "Localization": fd.get("localization_confidence"),
                    "Validation": (fd.get("validation") or {}).get("code"),
                    "Verification": (fd.get("verification") or {}).get("status")
                    or (fd.get("verification") or {}).get("dob_cross"),
                    "Status": fd.get("status"),
                }
            )
        st.dataframe(rows, use_container_width=True)
        st.markdown("#### Cross-field")
        st.json(d["cross_field_validation"])
        st.markdown("#### Derived (NID structure — birth governorate ≠ residence)")
        st.json(d["derived"])
        with st.expander("OCR candidates / provenance"):
            st.json(result.debug.get("ocr_candidates", {}))
        with st.expander("Transformations"):
            st.json(result.debug.get("transformations", {}))
        if result.errors:
            st.warning(result.errors)


if demo:
    from egy_nid.fixtures import place_card_in_scene, render_front_card

    card = render_front_card()
    scene = place_card_in_scene(card, (1280, 720), scale=0.65, margin=80, rotation_deg=8, perspective=0.08)
    run_one(scene, None, "Synthetic demo (not a real ID)")
else:
    if auto_file:
        img = np.array(Image.open(auto_file).convert("RGB"))[:, :, ::-1].copy()
        run_one(img, None, "Auto-detected side")
    if front_file:
        img = np.array(Image.open(front_file).convert("RGB"))[:, :, ::-1].copy()
        run_one(img, Side.FRONT, "Front")
    if back_file:
        img = np.array(Image.open(back_file).convert("RGB"))[:, :, ::-1].copy()
        run_one(img, Side.BACK, "Back")
