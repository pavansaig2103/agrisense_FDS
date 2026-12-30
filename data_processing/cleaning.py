"""Safe, copy-on-write dataframe cleaning operations."""
from __future__ import annotations
import pandas as pd

def fill_missing(frame: pd.DataFrame, strategy: str) -> pd.DataFrame:
    result = frame.copy()
    if strategy == "Mean":
        for col in result.select_dtypes(include="number"): result[col] = result[col].fillna(result[col].mean())
    elif strategy == "Median":
        for col in result.select_dtypes(include="number"): result[col] = result[col].fillna(result[col].median())
    elif strategy == "Mode":
        for col in result.columns:
            mode = result[col].mode(dropna=True)
            if not mode.empty: result[col] = result[col].fillna(mode.iloc[0])
    elif strategy == "Forward fill": result = result.ffill()
    elif strategy == "Backward fill": result = result.bfill()
    elif strategy == "Remove rows": result = result.dropna()
    else: raise ValueError(f"Unknown missing-value strategy: {strategy}")
    return result

def remove_duplicates(frame: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    result = frame.drop_duplicates().copy()
    return result, len(frame) - len(result)
