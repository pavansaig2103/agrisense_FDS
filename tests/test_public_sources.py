from datetime import date
import pandas as pd
import pytest
from integrations import public_sources

class Response:
    def __init__(self, payload): self.payload=payload
    def raise_for_status(self): pass
    def json(self): return self.payload

def test_no_key_fails_with_actionable_message(monkeypatch):
    monkeypatch.delenv("DATA_GOV_IN_API_KEY",raising=False)
    with pytest.raises(RuntimeError,match="DATA_GOV_IN_API_KEY"):
        public_sources.fetch_crop_production()

def test_crop_api_normalization_and_yield(monkeypatch):
    monkeypatch.setenv("DATA_GOV_IN_API_KEY","test-only")
    monkeypatch.setattr(public_sources.requests,"get",lambda *a,**k:Response({"records":[{"State_Name":"State X","District_Name":"District Y","Crop_Year":"2022","Season":"Rabi","Crop":"Wheat","Area_":"10","Production_":"25"}]}))
    frame,meta=public_sources.fetch_crop_production()
    assert frame.loc[0,"yield_t_per_ha"]==2.5
    assert meta["source"].startswith("data.gov.in")

def test_weather_validation():
    with pytest.raises(ValueError,match="Latitude"):
        public_sources.fetch_historical_weather(120,0,date(2024,1,1),date(2024,1,2))

def test_weather_response_shape(monkeypatch):
    payload={"daily":{"time":["2024-01-01"],"temperature_2m_mean":[20],"relative_humidity_2m_mean":[55],"precipitation_sum":[1.2]}}
    monkeypatch.setattr(public_sources.requests,"get",lambda *a,**k:Response(payload))
    frame,meta=public_sources.fetch_historical_weather(19,73,date(2024,1,1),date(2024,1,1))
    assert list(frame.columns)==["date","temperature_c","humidity_pct","rainfall_mm","latitude","longitude"]
    assert meta["count"]==1
