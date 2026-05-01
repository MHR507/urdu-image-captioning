from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.components.caption_display import render_caption
from app.components.image_uploader import render_image_uploader
from app.components.metrics_display import render_metrics
from src.inference import generate_caption


st.set_page_config(page_title="Urdu Image Captioning", layout="centered")

st.markdown(
    """
    <style>
    .urdu-caption, div[data-testid="stText"] {
        direction: rtl;
        text-align: right;
        font-family: "Noto Nastaliq Urdu", "Jameel Noori Nastaleeq", serif;
        line-height: 2;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Urdu Image Captioning")

uploaded = render_image_uploader()
checkpoint_path = st.sidebar.text_input("Checkpoint path", "models/local_best_checkpoint")

if uploaded is not None:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, use_container_width=True)

    if st.button("Generate caption", type="primary"):
        with st.spinner("Generating Urdu caption..."):
            try:
                caption = generate_caption(image, checkpoint_path=checkpoint_path)
                render_caption(caption)
            except Exception as exc:
                st.error(f"Could not generate a caption: {exc}")

render_metrics()
