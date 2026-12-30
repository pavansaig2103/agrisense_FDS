"""Common tabular transformations."""
from __future__ import annotations
import pandas as pd

def aggregate(frame: pd.DataFrame, groups: list[str], value: str, operation: str) -> pd.DataFrame:
    if operation not in {"sum", "mean", "median", "min", "max", "count"}: raise ValueError("Unsupported aggregation.")
    return frame.groupby(groups, dropna=False)[value].agg(operation).reset_index()

def merge_frames(left: pd.DataFrame, right: pd.DataFrame, keys: list[str], how: str = "inner") -> pd.DataFrame:
    if not keys: raise ValueError("At least one shared geographic or temporal key is required.")
    semantic = {"state", "state_name", "district", "district_name", "market", "location", "latitude", "longitude", "date", "year", "crop_year", "season", "crop", "commodity"}
    if not any(key.strip().lower() in semantic for key in keys):
        raise ValueError("Use a shared geographic, date/year, crop or commodity field as a join key. Arbitrary positional joins can create false relationships.")
    return left.merge(right, on=keys, how=how, suffixes=("_left", "_right"))
