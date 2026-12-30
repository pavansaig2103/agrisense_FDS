"""Session-scoped dataset registry. Original uploads are retained separately."""
from __future__ import annotations
import pandas as pd

def register(registry: dict, name: str, frame: pd.DataFrame) -> str:
    base, candidate, index = name, name, 2
    while candidate in registry:
        candidate, index = f"{base} ({index})", index + 1
    registry[candidate] = frame.copy(deep=True)
    return candidate

def read_upload(filename: str, payload: bytes) -> pd.DataFrame:
    from io import BytesIO
    if filename.lower().endswith(".csv"):
        return pd.read_csv(BytesIO(payload))
    if filename.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(BytesIO(payload))
    raise ValueError("Upload a CSV or Excel workbook.")
