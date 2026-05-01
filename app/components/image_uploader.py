import streamlit as st


def render_image_uploader():
    return st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=False,
    )
