from pathlib import Path

import streamlit as st


def load_css(path: str) -> None:
    """Load a stylesheet relative to the dashboard directory."""
    root = Path(__file__).resolve().parents[1]
    css = (root / path).read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
