# AgriSense

AgriSense is a Streamlit agricultural intelligence workspace for exploring agricultural tables, preparing data, evaluating models and exporting analysis. Its tagline is **Turning Agricultural Data Into Better Decisions.**

## Architecture

```text
app.py                         Streamlit application entry point
ui/application.py              Location-first six-section experience
components/ui.py               Shared headers and CSV export controls
config/settings.py             Product labels, navigation and color tokens
core/dataset_manager.py        Upload readers and non-overwriting registry
core/validation.py             Dataset inspection and required-column checks
integrations/public_sources.py OGD and Open-Meteo connectors with schema checks
data_processing/               Cleaning, manipulation and feature derivation
analytics/descriptive.py       Numeric summaries and computed textual insights
machine_learning/              Regression, classification, clusters, recommendations and projections
datasets/samples/              Public-source crop data and clearly labeled synthetic examples
datasets/documentation.md      Column units, source lineage and quality caveats
tests/                         Unit, connector and Streamlit navigation tests
```

Dataset state and activity are held in Streamlit session state. The interface is organized around Overview, Explore Data, Agricultural Trends, Crop Intelligence, Market Insights and Reports. Shared state and source metadata keep filters and exports tied to the selected dataset.

## Start the application

Python 3.10 or newer is recommended.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run app.py
```

The app opens on a broad public-source Indian crop dataset, alongside public-source weather and soil examples and a synthetic market demo. Use the sidebar to switch datasets and pages. Upload CSV or Excel files, or fetch a capped page of public Government OGD crop or mandi records from Explore Data. Open-Meteo weather can be fetched for coordinates and a date range entered by the user. New datasets are registered under unique names, and preprocessing changes affect the active session copy while the original is retained.

## Included sample data

`datasets/samples/crop_production.csv` contains 32,901 public-source records across 33 state and union territory labels, 613 district names, 62 dominant crop labels and agricultural years 1997–2015. Maharashtra is excluded from the bundled samples. Crop observations originate from Government DES records. Soil and climate covariates in the compilation come from SoilGrids 2.0 and NASA POWER. This is an attributed research compilation with documented quality caveats, not a fresh official download. The original source values are retained for audit. AgriSense flags 19 compiled yields above 200 t/ha and excludes those values from the cleaned model target.

`weather.csv` contains 48 annual summaries from Open-Meteo historical ERA5 data for eight Indian locations in 2010–2015. `soil.csv` contains district soil estimates for 617 state-district pairs derived from the compiled SoilGrids feature table. `market_prices.csv` remains synthetic because the official OGD mandi API requires an API key. Full field definitions, units, source lineage and limitations are in [`datasets/documentation.md`](datasets/documentation.md).

## Demo profiles

Use the **Demo profile** selector in the sidebar to switch among five fictional workspace profiles: Maya Deshmukh (Farmer), Arjun Mehta (Agricultural Analyst), Tara Iyer (Research Student), Neel Kulkarni (Agricultural Consultant) and Devika Rao (Administrator). Each profile has example saved-analysis labels and independent in-session activity. This is a role/profile demonstration only. It is not secure authentication, it has no production passwords, and it should not be used to protect confidential data.

## Public sources and credentials

On Explore Data, the public-source panel supports:

- District-wise crop production from the [Government of India OGD resource](https://data.gov.in/resource/district-wise-season-wise-crop-production-statistics-1997), resource `35be999b-0208-4354-b557-f6ca9a5355de`.
- Current mandi prices from the [Government of India OGD resource](https://data.gov.in/resource/current-daily-price-various-commodities-various-markets-mandi), resource `9ef84268-d588-465a-a308-a864a43d0070`.
- Historical daily weather from [Open-Meteo's archive API](https://open-meteo.com/en/docs/historical-weather-api), using user-entered coordinates and dates.

The two OGD APIs require a personal key configured as `DATA_GOV_IN_API_KEY`. Set it in the environment before launching Streamlit. The application never stores or displays the key. Returned datasets show their source and fetch timestamp. OGD availability, rate limits and publisher updates are outside this project's control. Each request is capped at 10,000 records; the connector supports an offset for paging broader extracts.

Example PowerShell setup for the current terminal:

```powershell
$env:DATA_GOV_IN_API_KEY = "your-data-gov-in-key"
streamlit run app.py
```

Weather data is gridded reanalysis, not a local rain gauge. Coordinates are required. No compatible public soil API is integrated. Soil datasets can be uploaded manually. Cross-dataset joins require a shared semantic location, time, crop or commodity key. Weather fetched only by coordinates cannot be safely joined to district-level records without an explicit location mapping supplied by the user.

## Workspace features

- Location-first dashboard, six sections, dataset registry, CSV and Excel upload, profiles and CSV export
- Missing-value and duplicate handling, filtering, sorting, aggregation, scaling, encoding and yield derivation
- Descriptive summaries, outlier ranges, distributions, correlation and interactive charts
- Holdout regression and evaluation, yield-band classification, clustering and content-based similarity recommendations
- PCA, truncated SVD and t-SNE projections
- Market-price summaries, comparison and time-series views
- CSV, Excel and PDF reporting, with ethics and transparency notes

## Tests

```powershell
python -m pip install pytest
python -m pytest -q
```

## Interpretation and limitations

Model metrics are calculated from the selected dataset and holdout split. They are not guarantees of future performance. Crop similarity scores reflect the uploaded records and selected fields, not validated agronomic suitability. Correlation is descriptive and does not establish causation. Verify units, data quality, geographic coverage and local recommendations before operational use.

The interface implements the source connectors described above and historical, data-backed views. It does not provide official soil data, collaborative filtering, chronological validation, hyperparameter search, or price forecasts. Production and area figures shown in the crop dashboard are estimates derived from recorded total area, dominant crop share and observed yield. PDF exports contain a textual summary and statistics, not embedded chart images. Model persistence is available for trained yield regressors. Demo profiles are not a security boundary. These areas should be considered before production deployment.

The ethics page uses the Five Cs framing of consent, clarity, consistency, control/transparency, and consequences/harm described in the [Data Ethics Repository](https://dataethicsrepository.iaa.ncsu.edu/2023/04/18/the-five-cs-five-framing-guidelines-to-help-you-think-about-building-data-products/).
