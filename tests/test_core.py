import pandas as pd
import pytest
from io import BytesIO
from pathlib import Path
from data_processing.cleaning import fill_missing, remove_duplicates
from data_processing.feature_engineering import add_yield
from data_processing.manipulation import aggregate, merge_frames
from core.dataset_manager import register, read_upload

def test_fill_median_and_remove_duplicates():
    frame = pd.DataFrame({"n": [1.0, None, 3.0], "c": ["a", "b", "b"]})
    assert fill_missing(frame, "Median")["n"].isna().sum() == 0
    result, removed = remove_duplicates(pd.concat([frame, frame.iloc[[0]]]))
    assert removed == 1 and len(result) == 3

def test_yield_handles_zero_area():
    out = add_yield(pd.DataFrame({"production": [10, 3], "area": [2, 0]}), "production", "area")
    assert out.loc[0, "yield_per_area"] == 5
    assert pd.isna(out.loc[1, "yield_per_area"])

def test_aggregate_and_merge():
    left = pd.DataFrame({"crop": ["rice", "rice", "wheat"], "production": [2, 4, 3]})
    assert aggregate(left, ["crop"], "production", "mean").set_index("crop").loc["rice", "production"] == 3
    assert len(merge_frames(left, pd.DataFrame({"crop": ["rice"], "rain": [10]}), ["crop"])) == 2

def test_merge_requires_semantic_key():
    with pytest.raises(ValueError,match="geographic, date/year"):
        merge_frames(pd.DataFrame({"id":[1]}),pd.DataFrame({"id":[1]}),["id"])

def test_registry_does_not_overwrite():
    registry = {"data": pd.DataFrame({"x": [1]})}
    name = register(registry, "data", pd.DataFrame({"x": [2]}))
    assert name == "data (2)" and registry["data"].iloc[0, 0] == 1

def test_unknown_cleaning_strategy_errors():
    with pytest.raises(ValueError): fill_missing(pd.DataFrame({"x": [1]}), "unknown")

def test_csv_and_excel_upload_readers():
    csv=read_upload("records.csv",b"crop,production\nrice,10\n")
    assert csv.iloc[0]["crop"]=="rice"
    buffer=BytesIO()
    pd.DataFrame({"crop":["wheat"],"production":[12]}).to_excel(buffer,index=False)
    excel=read_upload("records.xlsx",buffer.getvalue())
    assert excel.iloc[0]["production"]==12

def test_unknown_upload_format_errors():
    with pytest.raises(ValueError,match="CSV or Excel"):
        read_upload("records.json",b"{}")

def test_bundled_samples_are_multi_state_and_exclude_maharashtra():
    root=Path(__file__).resolve().parents[1]/"datasets"/"samples"
    crop=pd.read_csv(root/"crop_production.csv"); weather=pd.read_csv(root/"weather.csv"); soil=pd.read_csv(root/"soil.csv"); market=pd.read_csv(root/"market_prices.csv")
    assert crop.state.nunique()==33 and crop.district.nunique()==613 and crop.crop.nunique()==62
    assert "MAHARASHTRA" not in set(crop.state.str.upper())
    assert "MAHARASHTRA" not in set(weather.state.str.upper())
    assert "MAHARASHTRA" not in set(soil.state.str.upper())
    assert "MAHARASHTRA" not in set(market.state.str.upper())
    assert int(crop.yield_quality_flag.str.startswith("Review").sum())==19
