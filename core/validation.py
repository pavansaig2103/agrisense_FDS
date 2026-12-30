"""Dataset validation helpers."""
from __future__ import annotations
import pandas as pd

def inspect_dataset(frame: pd.DataFrame) -> dict:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame.")
    return {"rows": len(frame), "columns": len(frame.columns), "missing": int(frame.isna().sum().sum()), "duplicates": int(frame.duplicated().sum()), "numeric": list(frame.select_dtypes(include="number").columns), "categorical": list(frame.select_dtypes(exclude="number").columns), "memory_mb": round(frame.memory_usage(deep=True).sum() / 1024**2, 3)}

def validate_columns(frame: pd.DataFrame, columns: list[str]) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"Required columns are missing: {', '.join(missing)}")
