"""Small, explicit connectors for public agricultural/weather datasets.

Government API keys are read from DATA_GOV_IN_API_KEY and are never persisted
to a dataset or displayed. Public fetches fail loudly with actionable messages.
"""
from __future__ import annotations
import os
from datetime import date
from typing import Any
import pandas as pd
import requests

OGD_CROP_RESOURCE = "35be999b-0208-4354-b557-f6ca9a5355de"
OGD_MANDI_RESOURCE = "9ef84268-d588-465a-a308-a864a43d0070"
OGD_BASE = "https://api.data.gov.in/resource/"
OGD_LICENSE = "Government Open Data License - India"

def _api_key() -> str:
    key = os.getenv("DATA_GOV_IN_API_KEY", "").strip()
    if not key:
        raise RuntimeError("Set DATA_GOV_IN_API_KEY to a key from data.gov.in before requesting Government of India OGD records.")
    return key

def _records(resource_id: str, limit: int = 1000, offset: int = 0) -> tuple[pd.DataFrame, dict[str, Any]]:
    if limit < 1 or limit > 10000 or offset < 0: raise ValueError("Use a record limit from 1 to 10,000 and a non-negative offset.")
    params = {"api-key": _api_key(), "format": "json", "limit": limit, "offset": offset}
    try:
        response = requests.get(OGD_BASE + resource_id, params=params, timeout=(5, 30))
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException as exc:
        raise RuntimeError(f"Government OGD request failed: {exc}") from exc
    except ValueError as exc:
        raise RuntimeError("Government OGD returned malformed JSON.") from exc
    records = payload.get("records") if isinstance(payload, dict) else None
    if not isinstance(records, list):
        detail = payload.get("message", "No records field was returned") if isinstance(payload, dict) else "Unexpected response"
        raise RuntimeError(f"Government OGD response did not contain usable records. {detail}")
    frame = pd.DataFrame.from_records(records)
    if frame.empty: raise RuntimeError("The source returned zero records for this request.")
    metadata = {"total": payload.get("total"), "count": len(frame), "resource_id": resource_id, "source_updated": payload.get("updated_date") or payload.get("last_updated") or "Not provided by API"}
    return frame, metadata

def _normalize_headers(frame: pd.DataFrame) -> pd.DataFrame:
    result=frame.copy()
    result.columns=[str(column).strip().lower().replace(" ","_") for column in result.columns]
    return result

def fetch_crop_production(limit: int = 1000, offset: int = 0) -> tuple[pd.DataFrame, dict[str, Any]]:
    raw, meta = _records(OGD_CROP_RESOURCE, limit, offset)
    raw = _normalize_headers(raw)
    aliases = {"state_name":"state", "district_name":"district", "crop_year":"year", "season":"season", "crop":"crop", "area_":"area_hectares", "production_":"production_tonnes"}
    result = raw.rename(columns=aliases).copy()
    for column in ("year", "area_hectares", "production_tonnes"):
        if column in result: result[column] = pd.to_numeric(result[column], errors="coerce")
    required = {"state", "district", "year", "season", "crop", "area_hectares", "production_tonnes"}
    if not required.issubset(result.columns): raise RuntimeError(f"Crop resource schema changed. Missing {sorted(required-set(result.columns))}")
    result["yield_t_per_ha"] = result["production_tonnes"] / result["area_hectares"].where(result["area_hectares"] > 0)
    result = result.dropna(subset=["crop", "production_tonnes"])
    return result, {**meta, "dataset":"District-wise, season-wise crop production statistics", "source":"data.gov.in · Department of Agriculture and Farmers Welfare", "source_url":"https://data.gov.in/resource/district-wise-season-wise-crop-production-statistics-1997", "license":OGD_LICENSE}

def fetch_mandi_prices(limit: int = 1000, offset: int = 0) -> tuple[pd.DataFrame, dict[str, Any]]:
    raw, meta = _records(OGD_MANDI_RESOURCE, limit, offset)
    raw = _normalize_headers(raw)
    aliases = {"state":"state", "district":"district", "market":"market", "commodity":"commodity", "arrival_date":"date", "min_price":"min_price", "max_price":"max_price", "modal_price":"modal_price", "variety":"variety", "grade":"grade"}
    result = raw.rename(columns=aliases).copy()
    for column in ("min_price", "max_price", "modal_price"):
        if column in result: result[column] = pd.to_numeric(result[column], errors="coerce")
    if "date" in result: result["date"] = pd.to_datetime(result["date"], errors="coerce", dayfirst=True)
    required = {"state", "district", "market", "commodity", "date", "min_price", "max_price", "modal_price"}
    if not required.issubset(result.columns): raise RuntimeError(f"Mandi resource schema changed. Missing {sorted(required-set(result.columns))}")
    return result.dropna(subset=["commodity", "modal_price"]), {**meta, "dataset":"Current daily prices from agricultural markets (Mandi)", "source":"data.gov.in · Directorate of Marketing and Inspection · AGMARKNET", "source_url":"https://data.gov.in/resource/current-daily-price-various-commodities-various-markets-mandi", "license":OGD_LICENSE, "units":"INR per quintal"}

def fetch_historical_weather(latitude: float, longitude: float, start: date, end: date, timeout: int = 30) -> tuple[pd.DataFrame, dict[str, Any]]:
    if not (-90 <= latitude <= 90 and -180 <= longitude <= 180): raise ValueError("Latitude/longitude are outside valid WGS84 ranges.")
    if start > end: raise ValueError("Start date must be on or before end date.")
    params = {"latitude":latitude,"longitude":longitude,"start_date":start.isoformat(),"end_date":end.isoformat(),"daily":"temperature_2m_mean,relative_humidity_2m_mean,precipitation_sum","timezone":"auto"}
    try:
        response=requests.get("https://archive-api.open-meteo.com/v1/archive",params=params,timeout=(5,timeout)); response.raise_for_status(); payload=response.json()
    except requests.RequestException as exc: raise RuntimeError(f"Open-Meteo request failed: {exc}") from exc
    except ValueError as exc: raise RuntimeError("Open-Meteo returned malformed JSON.") from exc
    daily=payload.get("daily",{})
    if not daily.get("time"): raise RuntimeError(payload.get("reason","No daily weather observations were returned."))
    result=pd.DataFrame({"date":pd.to_datetime(daily["time"]),"temperature_c":daily.get("temperature_2m_mean"),"humidity_pct":daily.get("relative_humidity_2m_mean"),"rainfall_mm":daily.get("precipitation_sum")})
    result["latitude"]=latitude; result["longitude"]=longitude
    return result, {"dataset":"Historical daily weather reanalysis", "source":"Open-Meteo · ERA5/ERA5-Land reanalysis", "source_url":"https://open-meteo.com/en/docs/historical-weather-api", "license":"CC BY 4.0", "latitude":latitude, "longitude":longitude, "downloaded_at":pd.Timestamp.now(tz="UTC").isoformat(), "count":len(result)}
