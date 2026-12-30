"""Location-first AgriSense Streamlit experience."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
import os

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from analytics.descriptive import numeric_summary
from components.ui import page_header
from config.settings import APP_NAME, COLORS, NAVIGATION, TAGLINE
from core.dataset_manager import read_upload, register
from core.validation import inspect_dataset
from integrations.public_sources import fetch_crop_production, fetch_historical_weather, fetch_mandi_prices
from machine_learning.classification import CLASSIFIERS, classify_yield
from machine_learning.clustering import cluster
from machine_learning.recommendations import recommend_crops
from machine_learning.regression import MODELS, feature_effects, train_regressor


DEMO_USERS = {
    "maya_farmer": ("Maya Deshmukh", "Farmer"),
    "arjun_analyst": ("Arjun Mehta", "Agricultural Analyst"),
    "tara_student": ("Tara Iyer", "Research Student"),
    "neel_consultant": ("Neel Kulkarni", "Agricultural Consultant"),
    "admin_demo": ("Devika Rao", "Administrator"),
}

st.set_page_config(page_title=APP_NAME, page_icon="ðŸŒ¿", layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root{--forest:#173f31;--emerald:#2f7954;--leaf:#a9c47f;--paper:#f5f6f1;--ink:#202a24;--muted:#6f7a72;--line:#e1e7df}
.stApp{background:var(--paper);color:var(--ink);font-family:'DM Sans',sans-serif}
.block-container{padding:1.5rem 2.4rem 2.8rem;max-width:1380px}
[data-testid="stSidebar"]{background:#173f31;border-right:1px solid #244e3b}
[data-testid="stSidebar"] *{color:#f4f7f1}
[data-testid="stSidebar"] [data-testid="stRadio"] label{padding:.38rem .25rem;border-radius:8px}
[data-testid="stMetric"]{background:white;padding:13px 16px;border:1px solid var(--line);border-radius:12px;min-height:82px}
h1,h2,h3{font-family:'Manrope',sans-serif;color:var(--forest);letter-spacing:-.025em}
h1{font-size:2.1rem!important;margin-bottom:.2rem!important}h2{font-size:1.28rem!important}
[data-testid="stTabs"] button{font-weight:600}
div.stButton>button,div.stDownloadButton>button{border-radius:9px;font-weight:600;min-height:2.55rem}
.page-kicker{font-size:.73rem;text-transform:uppercase;letter-spacing:.13em;color:#64846c;font-weight:700;margin-bottom:.45rem}
.page-intro{color:#718076;font-size:.95rem;margin-bottom:1rem;max-width:760px}
.hero{padding:22px 26px;background:linear-gradient(110deg,#143b2b 0%,#22613b 58%,#6e984d 120%);border-radius:16px;color:#f5f8f3;margin-bottom:1rem}
.hero .page-kicker{color:#c2d7ae}.hero h1{color:#fff!important;margin:0!important}.hero p{color:#dce9d7;margin:.55rem 0 0}
.insight{background:#fff;border:1px solid var(--line);border-radius:12px;padding:13px 15px;min-height:88px}
.insight-title{font-family:'Manrope',sans-serif;font-weight:700;color:#234b36;margin-bottom:6px}.insight-body{font-size:.91rem;color:#59675d;line-height:1.45}
.source-note{border-left:3px solid #85a77d;background:#edf2e9;border-radius:0 9px 9px 0;padding:10px 14px;color:#536452;font-size:.86rem;margin:.5rem 0 1rem}
.quiet{color:#718076;font-size:.87rem}.section-gap{height:12px}
@media(max-width:900px){.block-container{padding:1.2rem 1rem 2rem}.hero{padding:20px}}
</style>
""", unsafe_allow_html=True)


def _source_meta(name: str, frame: pd.DataFrame) -> dict:
    if name == "India District Crop Production (public)":
        return {"dataset":"India district crop, soil and climate compilation, v2", "source":"Government DES crop records with SoilGrids and NASA POWER features, curated by India District Crop Dataset", "source_url":"https://github.com/priyanshupriyank04/india-district-crop-dataset", "license":"CC BY 4.0 compilation", "is_synthetic":False}
    if name == "India Weather Annual (public)":
        return {"dataset":"Annual weather reanalysis for eight Indian locations", "source":"Open-Meteo historical archive, ERA5 reanalysis", "source_url":"https://open-meteo.com/en/docs/historical-weather-api", "license":"CC BY 4.0", "is_synthetic":False}
    if name == "India District Soil Profile (public)":
        return {"dataset":"District soil profile derived from the India District Crop Dataset", "source":"SoilGrids 2.0 via India District Crop Dataset v2", "source_url":"https://github.com/priyanshupriyank04/india-district-crop-dataset", "license":"CC BY 4.0 compilation", "is_synthetic":False}
    return {"dataset":name, "source":"Synthetic AgriSense demonstration data", "source_url":"datasets/documentation.md", "license":"Demonstration data", "is_synthetic":True}


def _initialize_state() -> None:
    if "datasets" in st.session_state:
        pending=st.session_state.pop("pending_dataset",None)
        if pending in st.session_state.datasets:
            st.session_state.active_dataset=pending
            st.session_state.pop("selected_state",None)
            st.session_state.pop("selected_district",None)
        return
    sample_dir = Path(__file__).resolve().parents[1] / "datasets" / "samples"
    names = {"crop_production":"India District Crop Production (public)", "weather":"India Weather Annual (public)", "soil":"India District Soil Profile (public)"}
    ordered = sorted(sample_dir.glob("*.csv"), key=lambda path:(path.stem not in names, path.stem))
    st.session_state.datasets = {}
    st.session_state.dataset_meta = {}
    for path in ordered:
        name = names.get(path.stem, path.stem.replace("_"," ").title()+" (synthetic demo)")
        frame = pd.read_csv(path)
        st.session_state.datasets[name] = frame
        st.session_state.dataset_meta[name] = {**_source_meta(name,frame), "last_fetched":"Bundled with application", "status":"Available"}
    st.session_state.originals = {name:frame.copy(deep=True) for name,frame in st.session_state.datasets.items()}
    st.session_state.active_dataset = next(iter(st.session_state.datasets), None)
    st.session_state.current_page = NAVIGATION[0]
    st.session_state.demo_user = next(iter(DEMO_USERS))
    st.session_state.activity = {name:[] for name in DEMO_USERS}
    st.session_state.model_results = {}
    st.session_state.processing_log = []


def _header(title: str, description: str, hero: bool = False) -> None:
    if hero:
        page_header(title,description)
    else:
        st.markdown(f'<div class="page-kicker">AgriSense intelligence</div><h1>{title}</h1><div class="page-intro">{description}</div>',unsafe_allow_html=True)


def _column(frame: pd.DataFrame, names: tuple[str,...]) -> str | None:
    normalized = {str(col).strip().lower().replace(" ","_"):col for col in frame.columns}
    return next((normalized[name] for name in names if name in normalized),None)


def _location_filter(frame: pd.DataFrame, state: str | None, district: str | None) -> pd.DataFrame:
    result = frame.copy()
    state_col = _column(result,("state","state_name")); district_col = _column(result,("district","district_name"))
    if state_col and state and state != "All states":
        result = result[result[state_col].astype(str).str.casefold() == state.casefold()]
    if district_col and district and district != "All districts":
        result = result[result[district_col].astype(str).str.casefold() == district.casefold()]
    return result


def _crop_features(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    yield_col = _column(result,("yield_t_per_ha","yield_per_area"))
    total_area = _column(result,("area_hectares","total_area_ha"))
    share = _column(result,("dominant_share",))
    if yield_col and total_area and share:
        y = pd.to_numeric(result[yield_col],errors="coerce")
        area = pd.to_numeric(result[total_area],errors="coerce")
        fraction = pd.to_numeric(result[share],errors="coerce")
        result["estimated_dominant_area_ha"] = area * fraction
        result["estimated_dominant_production_tonnes"] = y * result["estimated_dominant_area_ha"]
        result.loc[(y<0)|(area<0)|(fraction<0)|(fraction>1),["estimated_dominant_area_ha","estimated_dominant_production_tonnes"]] = np.nan
    return result


def _weather_for_location(state: str | None, district: str | None) -> pd.DataFrame:
    for name,frame in st.session_state.datasets.items():
        if "rainfall_mm" not in frame or "temperature_c" not in frame or "year" not in frame:
            continue
        if name == st.session_state.active_dataset:
            continue
        candidate = _location_filter(frame,state,district)
        if not candidate.empty:
            return candidate
    return pd.DataFrame()


def _insights(frame: pd.DataFrame) -> list[tuple[str,str]]:
    data = _crop_features(frame)
    crop_col = _column(data,("crop","dominant_crop")); year_col = _column(data,("year","crop_year"))
    if data.empty or not crop_col:
        return [("Data coverage","Select a crop dataset with location and crop labels to calculate historical insights.")]
    results=[]
    if "estimated_dominant_production_tonnes" in data:
        ranked=data.groupby(crop_col)["estimated_dominant_production_tonnes"].sum(min_count=1).dropna().sort_values(ascending=False)
        if not ranked.empty: results.append(("Largest estimated production",f"{ranked.index[0]} leads with an estimated {ranked.iloc[0]:,.0f} tonnes across the selected records."))
    yield_col=_column(data,("yield_t_per_ha","yield_per_area"))
    if yield_col:
        means=data.groupby(crop_col)[yield_col].mean().dropna().sort_values(ascending=False)
        if not means.empty: results.append(("Highest mean yield",f"{means.index[0]} has the highest mean observed yield at {means.iloc[0]:.2f} t/ha."))
    if year_col and "estimated_dominant_production_tonnes" in data:
        yearly=data.groupby(year_col)["estimated_dominant_production_tonnes"].sum(min_count=1).dropna().sort_index()
        if len(yearly)>1:
            prior,current=yearly.iloc[-2],yearly.iloc[-1]
            change=(current-prior)/abs(prior)*100 if prior else None
            if change is not None: results.append(("Latest year change",f"Estimated production changed {change:+.1f}% from {int(yearly.index[-2])} to {int(yearly.index[-1])}."))
    season_col=_column(data,("season",))
    if season_col and "estimated_dominant_area_ha" in data:
        seasonal=data.groupby(season_col)["estimated_dominant_area_ha"].sum(min_count=1).dropna().sort_values(ascending=False)
        if not seasonal.empty: results.append(("Leading season",f"{seasonal.index[0]} has the largest estimated dominant-crop area in this selection."))
    return results[:4]


def _insight_cards(items: list[tuple[str,str]]) -> None:
    if not items:
        st.info("There are not enough valid observations to calculate an insight for this selection.")
        return
    columns=st.columns(min(3,len(items)))
    for index,(title,body) in enumerate(items):
        columns[index%len(columns)].markdown(f'<div class="insight"><div class="insight-title">{title}</div><div class="insight-body">{body}</div></div>',unsafe_allow_html=True)


def _sidebar() -> tuple[str,pd.DataFrame,str|None,str|None]:
    with st.sidebar:
        st.markdown("## ðŸŒ¿ AgriSense")
        st.caption("Farm data, made clear")
        st.radio("Workspace",NAVIGATION,key="current_page",label_visibility="collapsed")
        st.divider()
        user_keys=list(DEMO_USERS)
        user=st.selectbox("Profile",user_keys,key="demo_user",format_func=lambda key:f"{DEMO_USERS[key][0]} Â· {DEMO_USERS[key][1]}")
        choices=list(st.session_state.datasets)
        if not choices:
            st.warning("Upload a dataset from Explore Data to begin.")
            return st.session_state.current_page,pd.DataFrame(),None,None
        selected=st.selectbox("Active dataset",choices,key="active_dataset")
        frame=st.session_state.datasets[selected]
        state_col=_column(frame,("state","state_name")); district_col=_column(frame,("district","district_name"))
        state=None; district=None
        if state_col:
            states=sorted(frame[state_col].dropna().astype(str).unique().tolist())
            state_options=["All states"]+states
            preferred=next((item for item in states if item.upper()=="PUNJAB"),states[0] if states else None)
            if st.session_state.get("selected_state") not in state_options:
                st.session_state.selected_state=preferred if preferred else "All states"
            state=st.selectbox("State",state_options,key="selected_state")
            districts=sorted(frame.loc[frame[state_col].astype(str).str.casefold()==str(state).casefold(),district_col].dropna().astype(str).unique()) if district_col and state!="All states" else (sorted(frame[district_col].dropna().astype(str).unique()) if district_col else [])
            district_options=["All districts"]+districts
            preferred_district=next((item for item in districts if item.casefold()=="ludhiana"),districts[0] if districts else "All districts")
            if st.session_state.get("selected_district") not in district_options:
                st.session_state.selected_district=preferred_district
            district=st.selectbox("District",district_options,key="selected_district") if district_col else None
        st.caption(f"{len(frame):,} records Â· {len(frame.columns)} fields")
        meta=st.session_state.dataset_meta.get(selected,{})
        st.caption("Synthetic demonstration data" if meta.get("is_synthetic") else meta.get("source","Session dataset"))
        if st.button("Record this view",use_container_width=True):
            st.session_state.activity[user].insert(0,{"section":st.session_state.current_page,"dataset":selected,"state":state,"district":district})
            st.toast("View saved to this profile's session activity.")
    return st.session_state.current_page,frame,state,district


def _download_csv(frame: pd.DataFrame, name: str, key: str) -> None:
    st.download_button("Download filtered CSV",frame.to_csv(index=False).encode("utf-8"),name,"text/csv",key=key)


def _page_overview(frame: pd.DataFrame,state: str|None,district: str|None) -> None:
    person,role=DEMO_USERS[st.session_state.demo_user]
    place="All districts" if district=="All districts" else district or state or "Your location"
    _header(f"Farm overview · {place}","A clear view of crop history for your selected location.",hero=True)
    crop=_crop_features(_location_filter(frame,state,district))
    if crop.empty:
        st.info("This dataset has no records for the selected location. Choose another state, district or dataset in the sidebar.")
        return
    year_col=_column(crop,("year","crop_year")); crop_col=_column(crop,("crop","dominant_crop")); yield_col=_column(crop,("yield_t_per_ha","yield_per_area"))
    loc_label=f"{district}, {state}" if district and district!="All districts" else (state or "All available locations")
    st.markdown(f"**{loc_label}** &nbsp; Â· &nbsp; {crop[year_col].min():.0f}â€“{crop[year_col].max():.0f} &nbsp; Â· &nbsp; {role}",unsafe_allow_html=True)
    total_area=float(crop.get("estimated_dominant_area_ha",pd.Series(dtype=float)).sum())
    production=float(crop.get("estimated_dominant_production_tonnes",pd.Series(dtype=float)).sum())
    valid_yield=pd.to_numeric(crop[yield_col],errors="coerce").dropna() if yield_col else pd.Series(dtype=float)
    observed_crops=int(crop[crop_col].nunique()) if crop_col else 0
    kpis=st.columns(5)
    kpis[0].metric("Historical records",f"{len(crop):,}")
    kpis[1].metric("Crops observed",observed_crops)
    kpis[2].metric("Estimated crop area",f"{total_area:,.0f} ha" if total_area else "Unavailable")
    kpis[3].metric("Estimated production",f"{production:,.0f} t" if production else "Unavailable")
    kpis[4].metric("Mean observed yield",f"{valid_yield.mean():.2f} t/ha" if len(valid_yield) else "Unavailable")
    st.markdown('<div class="source-note">Area and production are estimates derived from total seasonal area Ã— dominant crop share, then multiplied by observed yield. They are not directly reported crop totals.</div>',unsafe_allow_html=True)
    left,right=st.columns([1.5,1],gap="large")
    with left:
        st.subheader("Estimated production trend")
        trend=crop.groupby(year_col,as_index=False)["estimated_dominant_production_tonnes"].sum(min_count=1)
        fig=px.line(trend,x=year_col,y="estimated_dominant_production_tonnes",markers=True,labels={year_col:"Agricultural year","estimated_dominant_production_tonnes":"Estimated production (tonnes)"},color_discrete_sequence=[COLORS["green"]])
        fig.update_layout(margin=dict(l=8,r=8,t=20,b=8),height=340,plot_bgcolor="white",paper_bgcolor="white",hovermode="x unified")
        st.plotly_chart(fig,width="stretch",config={"displaylogo":False})
    with right:
        st.subheader("Leading crops by estimated area")
        top=crop.groupby(crop_col)["estimated_dominant_area_ha"].sum(min_count=1).dropna().nlargest(7).sort_values()
        if top.empty: st.info("Area estimates are unavailable for this selection.")
        else:
            fig=px.bar(top,x=top.values,y=top.index,orientation="h",labels={"x":"Estimated dominant crop area (ha)","y":"Crop"},color=top.values,color_continuous_scale="Greens")
            fig.update_layout(showlegend=False,coloraxis_showscale=False,margin=dict(l=8,r=8,t=20,b=8),height=340,plot_bgcolor="white",paper_bgcolor="white")
            st.plotly_chart(fig,width="stretch",config={"displaylogo":False})
    st.subheader("Insights from your selection")
    _insight_cards(_insights(crop))
    weather=_weather_for_location(state,district)
    with st.expander("Weather and soil coverage for this location"):
        if weather.empty:
            st.info("Bundled weather reanalysis is available for eight districts and 2010â€“2015. No matching weather series is bundled for this selection.")
        else:
            st.caption("Open-Meteo ERA5 reanalysis Â· annual summaries Â· estimates, not local station readings")
            a,b,c=st.columns(3); a.metric("Mean annual rainfall",f"{weather.rainfall_mm.mean():,.0f} mm"); b.metric("Mean temperature",f"{weather.temperature_c.mean():.1f} Â°C"); c.metric("Weather years",f"{int(weather.year.min())}â€“{int(weather.year.max())}")
            wf=px.line(weather.sort_values("year"),x="year",y="rainfall_mm",markers=True,labels={"rainfall_mm":"Rainfall (mm/year)"},color_discrete_sequence=["#6d9f9a"])
            wf.update_layout(height=260,margin=dict(l=8,r=8,t=12,b=8),plot_bgcolor="white",paper_bgcolor="white")
            st.plotly_chart(wf,width="stretch")
        soil_name=next((name for name in st.session_state.datasets if name=="India District Soil Profile (public)"),None)
        if soil_name and district and district!="All districts":
            soil=st.session_state.datasets[soil_name]
            row=soil[(soil.state.str.casefold()==str(state).casefold())&(soil.district.str.casefold()==str(district).casefold())]
            if not row.empty: st.write(f"SoilGrids district estimate: pH **{row.iloc[0].soil_ph:.2f}**, total nitrogen **{row.iloc[0].soil_nitrogen_g_per_kg:.2f} g/kg**. These are district averages, not field tests.")
    st.caption(f"Crop source: {st.session_state.dataset_meta.get(st.session_state.active_dataset,{}).get('source','Selected dataset')}")


def _page_explore(frame: pd.DataFrame,state: str|None,district: str|None) -> None:
    _header("Explore data","Choose a dataset, filter it and view the records you need.")
    meta=st.session_state.dataset_meta.get(st.session_state.active_dataset,{})
    st.markdown(f'<div class="source-note"><b>{meta.get("dataset",st.session_state.active_dataset)}</b> Â· {meta.get("source","Session dataset")} Â· {meta.get("status","Available")} Â· last fetched {meta.get("last_fetched","Bundled")}</div>',unsafe_allow_html=True)
    with st.expander("Add data or refresh a public source"):
        st.caption("Upload CSV or Excel data for this session, or request a capped sample from a public source. Government OGD refresh needs DATA_GOV_IN_API_KEY in the app environment.")
        uploaded=st.file_uploader("Upload a dataset",type=["csv","xlsx","xls"],key="dataset_upload")
        if uploaded is not None and st.button("Add uploaded dataset",key="register_upload"):
            try:
                incoming=read_upload(uploaded.name,uploaded.getvalue())
                if incoming.empty: st.error("The uploaded file has no data rows.")
                else:
                    name=register(st.session_state.datasets,Path(uploaded.name).stem,incoming)
                    st.session_state.dataset_meta[name]={"dataset":uploaded.name,"source":"User uploaded session file","source_url":"User supplied","license":"User supplied","is_synthetic":False,"last_fetched":"Uploaded this session","status":"Available"}
                    st.session_state.originals[name]=incoming.copy(deep=True)
                    st.session_state.pending_dataset=name
                    st.toast(f"Added {len(incoming):,} records.")
                    st.rerun()
            except Exception as exc: st.error(f"Could not read this file: {exc}")
        source_col,limit_col=st.columns([2,1])
        source=source_col.selectbox("Public source",["Government crop production records","Government mandi prices"],key="public_source_choice")
        limit=limit_col.number_input("Maximum records",min_value=100,max_value=10000,value=1000,step=100,key="public_source_limit")
        if st.button("Fetch public records",key="fetch_public_records"):
            try:
                incoming,source_meta=(fetch_crop_production(int(limit)) if source.startswith("Government crop") else fetch_mandi_prices(int(limit)))
                name=register(st.session_state.datasets,"OGD " + source_meta["dataset"],incoming)
                st.session_state.dataset_meta[name]={**source_meta,"is_synthetic":False,"last_fetched":pd.Timestamp.now().strftime("%Y-%m-%d %H:%M UTC"),"status":"Available"}
                st.session_state.originals[name]=incoming.copy(deep=True)
                st.session_state.pending_dataset=name
                st.toast(f"Fetched {len(incoming):,} public records.")
                st.rerun()
            except Exception as exc: st.error(f"Public source refresh failed: {exc}")
        with st.expander("Weather refresh by coordinates"):
            st.caption("Open-Meteo returns historical daily reanalysis. Coordinates and date range are user-entered; no location is inferred.")
            a,b=st.columns(2)
            lat=a.number_input("Latitude",min_value=-90.,max_value=90.,value=30.9,step=.1,key="weather_lat")
            lon=b.number_input("Longitude",min_value=-180.,max_value=180.,value=75.85,step=.1,key="weather_lon")
            c,d=st.columns(2)
            start=c.date_input("Start date",value=pd.Timestamp("2020-01-01").date(),key="weather_start")
            end=d.date_input("End date",value=pd.Timestamp("2020-12-31").date(),key="weather_end")
            if st.button("Fetch weather history",key="fetch_weather"):
                try:
                    incoming,source_meta=fetch_historical_weather(lat,lon,start,end)
                    name=register(st.session_state.datasets,"Open-Meteo weather",incoming)
                    st.session_state.dataset_meta[name]={**source_meta,"is_synthetic":False,"last_fetched":pd.Timestamp.now().strftime("%Y-%m-%d %H:%M UTC"),"status":"Available"}
                    st.session_state.originals[name]=incoming.copy(deep=True)
                    st.session_state.pending_dataset=name
                    st.toast(f"Fetched {len(incoming):,} weather observations.")
                    st.rerun()
                except Exception as exc: st.error(f"Weather refresh failed: {exc}")
    filtered=_location_filter(frame,state,district)
    ycol=_column(filtered,("year","crop_year")); crop_col=_column(filtered,("crop","dominant_crop")); season_col=_column(filtered,("season",))
    filter_cols=st.columns(3)
    if crop_col:
        crops=sorted(filtered[crop_col].dropna().astype(str).unique())
        selected_crops=filter_cols[0].multiselect("Crop selection",crops,placeholder="All crops",key="explore_crops")
        if selected_crops: filtered=filtered[filtered[crop_col].astype(str).isin(selected_crops)]
    if season_col:
        seasons=sorted(filtered[season_col].dropna().astype(str).unique())
        selected_seasons=filter_cols[1].multiselect("Season",seasons,placeholder="All seasons",key="explore_seasons")
        if selected_seasons: filtered=filtered[filtered[season_col].astype(str).isin(selected_seasons)]
    if ycol:
        years=pd.to_numeric(filtered[ycol],errors="coerce").dropna()
        if len(years) and years.min()<years.max():
            year_range=filter_cols[2].slider("Year range",int(years.min()),int(years.max()),(int(years.min()),int(years.max())),key="explore_years")
            filtered=filtered[pd.to_numeric(filtered[ycol],errors="coerce").between(*year_range)]
    search=st.text_input("Search visible records",placeholder="Search crop, district, seasonâ€¦")
    if search:
        text_cols=list(filtered.select_dtypes(exclude="number").columns)
        if text_cols: filtered=filtered[filtered[text_cols].astype(str).apply(lambda column:column.str.contains(search,case=False,regex=False)).any(axis=1)]
    info=inspect_dataset(filtered)
    metrics=st.columns(5)
    metrics[0].metric("Matching records",f"{info['rows']:,}")
    metrics[1].metric("Fields",info["columns"])
    metrics[2].metric("Missing values",f"{info['missing']:,}")
    metrics[3].metric("Duplicate rows",f"{info['duplicates']:,}")
    metrics[4].metric("Available crops",filtered[crop_col].nunique() if crop_col else "â€”")
    st.subheader("Filtered preview")
    selected_columns=st.multiselect("Columns to display",list(filtered.columns),default=list(filtered.columns[:min(7,len(filtered.columns))]),key="explore_columns")
    st.dataframe(filtered[selected_columns].head(25),width="stretch",hide_index=True)
    _download_csv(filtered,"agrisense_filtered_records.csv","explore_csv")
    with st.expander("Detailed records and column profile"):
        st.caption(f"Showing up to 2,000 of {len(filtered):,} filtered records.")
        st.dataframe(filtered.head(2000),width="stretch",hide_index=True)
        st.dataframe(pd.DataFrame({"Column":filtered.columns,"Type":filtered.dtypes.astype(str).values,"Missing":filtered.isna().sum().values,"Unique":filtered.nunique(dropna=True).values}),width="stretch",hide_index=True)
    with st.expander("Prepare the active working copy"):
        st.caption("The original dataset stays available in the registry. Operations here update only the active session copy.")
        operation=st.selectbox("Operation",["Remove duplicate rows","Drop missing rows","Fill numeric missing values with median","Drop columns","Rename a column"],key="explore_operation")
        result=frame.copy()
        if operation=="Remove duplicate rows": result=result.drop_duplicates()
        elif operation=="Drop missing rows": result=result.dropna()
        elif operation=="Fill numeric missing values with median":
            nums=list(result.select_dtypes(include="number"))
            if nums: result[nums]=result[nums].fillna(result[nums].median())
            else: st.info("No numeric columns are available to fill.")
        elif operation=="Drop columns":
            columns=st.multiselect("Columns to remove",list(frame.columns),key="explore_drop_cols")
            result=result.drop(columns=columns)
        elif operation=="Rename a column":
            column=st.selectbox("Column",list(frame.columns),key="explore_rename_col")
            new_name=st.text_input("New column name",value=column,key="explore_new_name")
            if new_name.strip(): result=result.rename(columns={column:new_name.strip()})
        st.write(f"Original: {len(frame):,} rows Ã— {len(frame.columns)} columns Â· Result: {len(result):,} rows Ã— {len(result.columns)} columns")
        if st.button("Apply to active working copy",type="primary",key="apply_preprocess"):
            st.session_state.datasets[st.session_state.active_dataset]=result
            st.session_state.processing_log.append({"dataset":st.session_state.active_dataset,"operation":operation,"before":len(frame),"after":len(result)})
            st.rerun()


def _page_trends(frame: pd.DataFrame,state: str|None,district: str|None) -> None:
    _header("Agricultural trends","Historical crop performance for the selected location. Every chart uses the same location and time filters.")
    data=_crop_features(_location_filter(frame,state,district))
    if data.empty or "estimated_dominant_production_tonnes" not in data:
        st.warning("The active dataset needs yield, total area and dominant crop share to derive the historical production estimate.")
        return
    year_col=_column(data,("year","crop_year")); crop_col=_column(data,("crop","dominant_crop")); season_col=_column(data,("season",))
    years=sorted(pd.to_numeric(data[year_col],errors="coerce").dropna().astype(int).unique())
    if len(years)>1:
        selected_range=st.slider("Analysis years",min(years),max(years),(min(years),max(years)),key="trend_year_range")
        data=data[pd.to_numeric(data[year_col],errors="coerce").between(*selected_range)]
    crop_counts=data[crop_col].value_counts()
    defaults=crop_counts.head(min(5,len(crop_counts))).index.astype(str).tolist()
    crops=st.multiselect("Compare crops",sorted(data[crop_col].dropna().astype(str).unique()),default=defaults,key="trend_crop_filter")
    if crops: data=data[data[crop_col].astype(str).isin(crops)]
    production_tab,yield_tab,season_tab,compare_tab=st.tabs(["Production and area","Yield","Seasons","Year comparison and relationships"])
    with production_tab:
        st.subheader("Estimated crop production over time")
        st.caption("Derived from estimated dominant-crop area Ã— observed yield. Hover for values and use the legend to isolate crops.")
        trend=data.groupby([year_col,crop_col],as_index=False).agg(estimated_production_tonnes=("estimated_dominant_production_tonnes","sum"),estimated_area_ha=("estimated_dominant_area_ha","sum"))
        fig=px.line(trend,x=year_col,y="estimated_production_tonnes",color=crop_col,markers=True,hover_data={"estimated_area_ha":":,.0f"},labels={year_col:"Agricultural year",crop_col:"Crop","estimated_production_tonnes":"Estimated production (tonnes)"})
        fig.update_layout(height=410,hovermode="x unified",margin=dict(l=12,r=12,t=20,b=12),paper_bgcolor="white",plot_bgcolor="white")
        st.plotly_chart(fig,width="stretch",config={"displaylogo":False})
        area_fig=px.line(trend,x=year_col,y="estimated_area_ha",color=crop_col,markers=True,labels={year_col:"Agricultural year",crop_col:"Crop","estimated_area_ha":"Estimated dominant crop area (ha)"})
        area_fig.update_layout(height=320,hovermode="x unified",margin=dict(l=12,r=12,t=15,b=12),paper_bgcolor="white",plot_bgcolor="white")
        st.plotly_chart(area_fig,width="stretch",config={"displaylogo":False})
    with yield_tab:
        yield_col=_column(data,("yield_t_per_ha","yield_per_area"))
        if not yield_col: st.info("Yield is not available in this dataset.")
        else:
            y=data.groupby([year_col,crop_col],as_index=False).agg(production=("estimated_dominant_production_tonnes","sum"),area=("estimated_dominant_area_ha","sum"))
            y["weighted_yield_t_per_ha"]=y.production/y.area.where(y.area>0)
            fig=px.line(y,x=year_col,y="weighted_yield_t_per_ha",color=crop_col,markers=True,labels={year_col:"Agricultural year",crop_col:"Crop","weighted_yield_t_per_ha":"Estimated weighted yield (t/ha)"})
            fig.update_layout(height=390,hovermode="x unified",margin=dict(l=12,r=12,t=15,b=12),paper_bgcolor="white",plot_bgcolor="white")
            st.plotly_chart(fig,width="stretch",config={"displaylogo":False})
            crop_rank=data.groupby(crop_col)[yield_col].agg(["min","mean","max"]).sort_values("mean",ascending=False).reset_index()
            st.caption(f"Highest mean: {crop_rank.iloc[0][crop_col]} ({crop_rank.iloc[0]['mean']:.2f} t/ha). Lowest mean: {crop_rank.iloc[-1][crop_col]} ({crop_rank.iloc[-1]['mean']:.2f} t/ha).")
    with season_tab:
        if not season_col: st.info("This dataset has no season field.")
        else:
            season=data.groupby(season_col,as_index=False).agg(estimated_production_tonnes=("estimated_dominant_production_tonnes","sum"),estimated_area_ha=("estimated_dominant_area_ha","sum"))
            left,right=st.columns(2)
            left.plotly_chart(px.bar(season,x=season_col,y="estimated_production_tonnes",color=season_col,labels={season_col:"Season","estimated_production_tonnes":"Estimated production (tonnes)"}),width="stretch")
            right.plotly_chart(px.bar(season,x=season_col,y="estimated_area_ha",color=season_col,labels={season_col:"Season","estimated_area_ha":"Estimated crop area (ha)"}),width="stretch")
            st.caption("Season values follow the selected dataset. They are not inferred where the source does not report a season.")
    with compare_tab:
        st.subheader("Compare two years")
        available=sorted(pd.to_numeric(data[year_col],errors="coerce").dropna().astype(int).unique())
        if len(available)>=2:
            c1,c2=st.columns(2); first=c1.selectbox("Earlier year",available,index=0,key="compare_first_year"); second=c2.selectbox("Later year",available,index=len(available)-1,key="compare_second_year")
            if first==second: st.info("Choose two different years for a change calculation.")
            else:
                year_compare=data[data[year_col].isin([first,second])].groupby([year_col,crop_col],as_index=False).agg(production=("estimated_dominant_production_tonnes","sum"),area=("estimated_dominant_area_ha","sum"))
                year_compare["yield_t_per_ha"]=year_compare.production/year_compare.area.where(year_compare.area>0)
                p=year_compare.pivot(index=crop_col,columns=year_col,values="production").reindex(columns=[first,second]); p["production change %"]=np.where(p[first].fillna(0)!=0,(p[second]-p[first])/p[first].abs()*100,np.nan)
                st.dataframe(p.reset_index().rename(columns={first:f"Production {first} (t)",second:f"Production {second} (t)"}),width="stretch",hide_index=True)
                st.plotly_chart(px.bar(p.reset_index(),x="production change %",y=crop_col,orientation="h",color="production change %",color_continuous_scale="RdYlGn",labels={"production change %":"Estimated production change (%)"}),width="stretch")
        st.subheader("Relationships in available numeric features")
        candidates=[col for col in ("rainfall_mm","temperature_c","humidity_pct","soil_ph","soil_nitrogen_g_per_kg","estimated_dominant_area_ha","estimated_dominant_production_tonnes","yield_t_per_ha","dominant_share") if col in data and pd.api.types.is_numeric_dtype(data[col])]
        if len(candidates)>=2:
            corr=data[candidates].corr(); st.plotly_chart(px.imshow(corr,text_auto=".2f",color_continuous_scale="RdYlGn",zmin=-1,zmax=1,aspect="auto"),width="stretch")
            st.caption("Correlation describes association in these records. It does not establish causation.")
        else: st.info("Select a dataset with at least two numeric agricultural features to view correlation.")
        rankings=data.groupby(crop_col,as_index=False).agg(production=("estimated_dominant_production_tonnes","sum"),area=("estimated_dominant_area_ha","sum"))
        rankings["weighted_yield"]=rankings.production/rankings.area.where(rankings.area>0)
        r1,r2=st.columns(2)
        r1.plotly_chart(px.bar(rankings.nlargest(10,"production").sort_values("production"),x="production",y=crop_col,orientation="h",labels={"production":"Estimated production (t)"},color_discrete_sequence=[COLORS["green"]]),width="stretch")
        r2.plotly_chart(px.bar(rankings.nlargest(10,"weighted_yield").sort_values("weighted_yield"),x="weighted_yield",y=crop_col,orientation="h",labels={"weighted_yield":"Weighted yield (t/ha)"},color_discrete_sequence=["#87a870"]),width="stretch")


def _page_crop_intelligence(frame: pd.DataFrame,state: str|None,district: str|None) -> None:
    _header("Crop intelligence","Train models and compare crop conditions using observed district-year records.")
    base=_crop_features(frame)
    yield_col=_column(base,("yield_t_per_ha","yield_per_area")); crop_col=_column(base,("crop","dominant_crop"))
    model_tab,suitability_tab,clusters_tab=st.tabs(["Yield prediction","Crop similarity","District patterns"])
    with model_tab:
        if not yield_col:
            st.info("The selected dataset has no numeric yield target. Choose the public crop dataset or upload a suitable table.")
        else:
            scope=st.selectbox("Training scope",["All available locations","Selected location"],key="model_scope")
            training=base if scope=="All available locations" else _location_filter(base,state,district)
            nums=list(training.select_dtypes(include="number"))
            target=yield_col
            excluded_tokens=("yield_source","production_est","share")
            defaults=[col for col in ("year","season","crop","area_hectares","rainfall_mm","temperature_c","soil_ph","soil_nitrogen_g_per_kg") if col in training and col!=target and not any(token in col.lower() for token in excluded_tokens)]
            choices=[col for col in training.columns if col!=target and not any(token in col.lower() for token in excluded_tokens)]
            left,right=st.columns([2,1])
            features=left.multiselect("Model inputs",choices,default=defaults,key="yield_features")
            algorithm=right.selectbox("Regression model",list(MODELS),index=list(MODELS).index("Random Forest"),key="yield_algorithm")
            split=st.slider("Test share",.15,.35,.2,.05,key="yield_test_size")
            st.caption("The model target is observed yield. Derived crop production, original source yield and crop share are excluded from the default predictors to reduce leakage.")
            if st.button("Train and evaluate",type="primary",key="train_yield_model"):
                try: st.session_state.model_results["yield"] = train_regressor(training,target,features,algorithm,split)
                except Exception as exc: st.error(str(exc))
            result=st.session_state.model_results.get("yield")
            if result:
                cols=st.columns(4)
                for col,(metric,value) in zip(cols,result["metrics"].items()): col.metric(metric,f"{value:.3g}")
                prediction=result["predictions"].copy(); prediction["residual"]=prediction.actual-prediction.predicted
                fit=px.scatter(prediction,x="actual",y="predicted",opacity=.65,labels={"actual":"Observed yield (t/ha)","predicted":"Predicted yield (t/ha)"})
                lo=min(prediction.actual.min(),prediction.predicted.min()); hi=max(prediction.actual.max(),prediction.predicted.max()); fit.add_shape(type="line",x0=lo,y0=lo,x1=hi,y1=hi,line={"dash":"dash","color":"#809084"})
                st.plotly_chart(fit,width="stretch")
                effects=feature_effects(result)
                if not effects.empty: st.plotly_chart(px.bar(effects.head(12).sort_values("value"),x="value",y="feature",orientation="h",labels={"value":effects.iloc[0].measure,"feature":"Feature"},color_discrete_sequence=[COLORS["green"]]),width="stretch")
                with st.expander("Estimate a yield for entered conditions"):
                    values={}; fields=st.columns(min(3,max(1,len(result["features"]))))
                    for i,feature in enumerate(result["features"]):
                        field=fields[i%len(fields)]
                        if pd.api.types.is_numeric_dtype(training[feature]):
                            series=pd.to_numeric(training[feature],errors="coerce").dropna(); values[feature]=field.number_input(feature,value=float(series.median()) if len(series) else 0.,key=f"yield_input_{feature}")
                        else:
                            options=training[feature].dropna().astype(str).unique().tolist()
                            values[feature]=field.selectbox(feature,options,key=f"yield_input_{feature}") if options else field.text_input(feature,key=f"yield_input_{feature}")
                    if st.button("Estimate",key="predict_yield"):
                        try: st.success(f"Estimated yield: {float(result['pipeline'].predict(pd.DataFrame([values],columns=result['features']))[0]):.3g} t/ha Â· {result['model']}")
                        except Exception as exc: st.error(str(exc))
                with st.expander("Classification of yield bands"):
                    class_features=st.multiselect("Numeric risk predictors",[col for col in nums if col!=target and not any(term in col.lower() for term in ("yield","production","share"))],default=[col for col in defaults if col in nums][:4],key="risk_features")
                    classifier=st.selectbox("Classifier",list(CLASSIFIERS),key="risk_classifier")
                    if st.button("Evaluate yield bands",key="run_risk"):
                        try: st.session_state.model_results["risk"]=classify_yield(training,target,class_features,classifier)
                        except Exception as exc: st.error(str(exc))
                    risk=st.session_state.model_results.get("risk")
                    if risk:
                        m=st.columns(4)
                        for col,(label,value) in zip(m,risk["metrics"].items()): col.metric(label,f"{value:.3f}")
                        st.plotly_chart(px.imshow(risk["confusion"],text_auto=True,labels={"x":"Predicted","y":"Observed"},color_continuous_scale="Greens"),width="stretch")
                        st.caption("Yield bands are dataset quantiles. This is statistical yield-risk classification, not disease diagnosis.")
    with suitability_tab:
        local=_location_filter(base,state,district)
        if not crop_col: st.info("The active dataset needs an observed crop label for historical similarity recommendations.")
        else:
            available=[col for col in ("soil_ph","soil_nitrogen_g_per_kg","rainfall_mm","temperature_c","humidity_pct") if col in local and pd.to_numeric(local[col],errors="coerce").notna().any()]
            if not available: st.info("No numeric soil or weather features are available for this selection.")
            else:
                st.caption("Recommendations rank historical crop records by standardized condition similarity. The score is not a probability or agronomic guarantee.")
                conditions={}; inputs=st.columns(min(3,len(available)))
                for i,feature in enumerate(available):
                    values=pd.to_numeric(local[feature],errors="coerce").dropna()
                    conditions[feature]=inputs[i%len(inputs)].number_input(feature,value=float(values.median()),key=f"crop_condition_{feature}")
                if st.button("Find similar crop outcomes",type="primary",key="run_crop_recommendation"):
                    try: st.session_state.model_results["recommendation"]=recommend_crops(local,crop_col,available,conditions,top_n=8)
                    except Exception as exc: st.error(str(exc))
                recommendation=st.session_state.model_results.get("recommendation")
                if recommendation is not None:
                    st.dataframe(recommendation,width="stretch",hide_index=True)
                    if "suitability score" in recommendation: st.plotly_chart(px.bar(recommendation.sort_values("suitability score"),x="suitability score",y=crop_col,orientation="h",labels={"suitability score":"Relative similarity score"},color_discrete_sequence=[COLORS["green"]]),width="stretch")
    with clusters_tab:
        numeric=[col for col in ("rainfall_mm","temperature_c","humidity_pct","soil_ph","soil_nitrogen_g_per_kg","estimated_dominant_area_ha","yield_t_per_ha") if col in base]
        if len(numeric)<2: st.info("At least two numeric agricultural features are needed for clustering.")
        else:
            features=st.multiselect("Clustering features",numeric,default=numeric[:min(4,len(numeric))],key="cluster_features_redesign")
            count=st.slider("Number of groups",2,8,4,key="cluster_count_redesign")
            if st.button("Group similar records",key="run_clusters_redesign"):
                try: st.session_state.model_results["clusters"]=cluster(base,features,count)
                except Exception as exc: st.error(str(exc))
            result=st.session_state.model_results.get("clusters")
            if result:
                st.metric("Silhouette score",f"{result['silhouette']:.3f}")
                if len(features)>=2: st.plotly_chart(px.scatter(result["frame"],x=features[0],y=features[1],color=result["frame"].cluster.astype(str),opacity=.65,labels={"color":"Group"}),width="stretch")
                st.dataframe(result["profile"],width="stretch")
                st.caption("Clusters summarize similarity in the selected measurements. They are not quality rankings.")


def _page_market(frame: pd.DataFrame,state: str|None,district: str|None) -> None:
    _header("Market insights","Compare available price history and check where each record came from.")
    data=frame.copy()
    meta=st.session_state.dataset_meta.get(st.session_state.active_dataset,{})
    if meta.get("is_synthetic") or "DEMO-" in " ".join(data.select_dtypes(exclude="number").astype(str).head(50).values.ravel()):
        st.warning("This bundled market series is synthetic demonstration data. It is not an official mandi quote and should not guide a transaction.")
    data_col=_column(data,("date","arrival_date")); price_col=_column(data,("modal_price","price")); commodity_col=_column(data,("commodity","crop"))
    if not data_col or not price_col:
        st.info("Choose a market dataset with a date and a numeric price field. You can upload a CSV or refresh Government OGD mandi data from Explore Data.")
        return
    data[data_col]=pd.to_datetime(data[data_col],errors="coerce"); data[price_col]=pd.to_numeric(data[price_col],errors="coerce"); data=data.dropna(subset=[data_col,price_col])
    if commodity_col:
        commodities=sorted(data[commodity_col].dropna().astype(str).unique()); chosen=st.multiselect("Commodities",commodities,default=commodities[:min(4,len(commodities))],key="market_commodities")
        if chosen: data=data[data[commodity_col].astype(str).isin(chosen)]
    a,b,c=st.columns(3); a.metric("Mean modal price",f"INR {data[price_col].mean():,.0f}/quintal"); b.metric("Minimum",f"INR {data[price_col].min():,.0f}"); c.metric("Maximum",f"INR {data[price_col].max():,.0f}")
    left,right=st.columns([1.4,1])
    with left:
        group=[data_col]+([commodity_col] if commodity_col else [])
        trend=data.groupby(group,as_index=False)[price_col].mean().sort_values(data_col)
        st.plotly_chart(px.line(trend,x=data_col,y=price_col,color=commodity_col if commodity_col else None,markers=True,labels={price_col:"Modal price (INR per quintal)"}),width="stretch")
    with right:
        st.plotly_chart(px.box(data,x=commodity_col,y=price_col,color=commodity_col,points="outliers",labels={price_col:"Modal price (INR per quintal)"}) if commodity_col else px.histogram(data,x=price_col),width="stretch")
    if "market" in data:
        market=data.groupby("market",as_index=False)[price_col].mean().sort_values(price_col)
        st.plotly_chart(px.bar(market,x=price_col,y="market",orientation="h",labels={price_col:"Mean modal price (INR per quintal)"},color_discrete_sequence=[COLORS["green"]]),width="stretch")
    _download_csv(data,"agrisense_market_filtered.csv","market_csv")


def _page_reports(frame: pd.DataFrame,state: str|None,district: str|None) -> None:
    _header("Reports","Export the selected location, filters and computed statistics for a class, meeting or field review.")
    data=_location_filter(frame,state,district)
    meta=st.session_state.dataset_meta.get(st.session_state.active_dataset,{})
    st.write(f"**Location:** {district if district and district!='All districts' else state or 'All available records'}")
    st.write(f"**Dataset:** {meta.get('dataset',st.session_state.active_dataset)}")
    st.write(f"**Source:** {meta.get('source','Session data')} Â· **Status:** {meta.get('status','Available')} Â· **Last fetched:** {meta.get('last_fetched','Bundled')}")
    info=inspect_dataset(data); columns=st.columns(4)
    columns[0].metric("Records",f"{info['rows']:,}"); columns[1].metric("Variables",info["columns"]); columns[2].metric("Missing",info["missing"]); columns[3].metric("Duplicates",info["duplicates"])
    st.subheader("Calculated statistical summary")
    summary=numeric_summary(data)
    if summary.empty: st.info("No numeric fields are available for statistical summary.")
    else: st.dataframe(summary,width="stretch")
    st.subheader("Data-backed insights")
    _insight_cards(_insights(data))
    _download_csv(data,"agrisense_location_report.csv","reports_csv")
    buffer=BytesIO()
    with pd.ExcelWriter(buffer,engine="openpyxl") as writer:
        data.to_excel(writer,index=False,sheet_name="Filtered records")
        if not summary.empty: summary.to_excel(writer,sheet_name="Statistics")
        if st.session_state.processing_log: pd.DataFrame(st.session_state.processing_log).to_excel(writer,index=False,sheet_name="Processing log")
    st.download_button("Download Excel report",buffer.getvalue(),"agrisense_report.xlsx","application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    with st.expander("Data sources, ethics and interpretation"):
        st.markdown("""
        - Crop rows come from Government DES source records through an attributed public research compilation. Soil and climate features are district estimates.
        - Bundled weather is ERA5 reanalysis for eight districts. It is not station data.
        - Bundled market values are synthetic. Use official OGD mandi records for market interpretation.
        - Historical patterns do not guarantee future outcomes. Correlation does not establish causation.
        - Yield predictions are decision-support estimates. Validate location coverage, units and model performance with local expertise.
        - Crop labels record historical planting choices. Similarity scores do not prove agronomic suitability.
        """)


def main() -> None:
    _initialize_state()
    page,frame,state,district=_sidebar()
    if page=="Overview": _page_overview(frame,state,district)
    elif page=="Explore Data": _page_explore(frame,state,district)
    elif page=="Agricultural Trends": _page_trends(frame,state,district)
    elif page=="Crop Intelligence": _page_crop_intelligence(frame,state,district)
    elif page=="Market Insights": _page_market(frame,state,district)
    else: _page_reports(frame,state,district)


if __name__ == "__main__":
    main()


