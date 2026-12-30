"""Descriptive analysis and traceable text insights."""
import pandas as pd

def numeric_summary(frame: pd.DataFrame) -> pd.DataFrame:
    numeric = frame.select_dtypes(include="number")
    if numeric.empty: return pd.DataFrame()
    summary = numeric.describe().T
    summary["median"] = numeric.median()
    summary["mode"] = numeric.mode().iloc[0] if not numeric.mode().empty else float("nan")
    summary["variance"] = numeric.var()
    summary["skewness"] = numeric.skew()
    summary["kurtosis"] = numeric.kurt()
    summary["iqr"] = numeric.quantile(.75) - numeric.quantile(.25)
    return summary

def insights(frame: pd.DataFrame) -> list[str]:
    out = []
    numeric = frame.select_dtypes(include="number")
    for col in numeric:
        series = numeric[col].dropna()
        if len(series) > 1: out.append(f"{col}: median {series.median():,.3g}, spread (IQR) {series.quantile(.75)-series.quantile(.25):,.3g}, based on {len(series):,} observed values.")
    for col in frame.select_dtypes(exclude="number"):
        counts = frame[col].value_counts(dropna=True)
        if len(counts): out.append(f"{col}: most frequent value is {counts.index[0]} ({counts.iloc[0]:,} records).")
    return out[:12]
