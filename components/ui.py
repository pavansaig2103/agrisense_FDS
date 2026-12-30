"""Reusable, small Streamlit components shared by application sections."""
from __future__ import annotations
import pandas as pd
import streamlit as st

def page_header(title: str, subtitle: str) -> None:
    st.markdown(f'<div class="hero"><div class="eyebrow">Agricultural intelligence workspace</div><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)

def csv_download(frame: pd.DataFrame, filename: str = "agrisense_export.csv") -> None:
    st.download_button("Download CSV", frame.to_csv(index=False).encode("utf-8"), filename, "text/csv", key=f"dl_{filename}_{len(frame)}")
