import streamlit as st


def render_metrics(metrics: dict | None = None) -> None:
    if not metrics:
        return
    st.subheader("Evaluation")
    cols = st.columns(len(metrics))
    for col, (name, value) in zip(cols, metrics.items()):
        display_value = f"{value:.3f}" if isinstance(value, float) else str(value)
        col.metric(name.upper(), display_value)
