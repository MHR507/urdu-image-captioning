import html

import streamlit as st


def render_caption(caption: str) -> None:
    safe_caption = html.escape(caption)
    st.markdown(f'<div class="urdu-caption"><h2>{safe_caption}</h2></div>', unsafe_allow_html=True)
