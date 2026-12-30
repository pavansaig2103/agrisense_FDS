# Sample dataset documentation

## `crop_production.csv`

This is a public-source, multi-state Indian district dataset. It contains 32,901 district × agricultural year × season records covering 33 states and union territories, 613 district names, 62 dominant crop labels and years 1997–2015. Maharashtra records are excluded from this bundled sample. It is bundled as `India District Crop Production (public)` in the app.

The compilation combines crop statistics from the Government of India Directorate of Economics and Statistics (DES), district soil estimates from SoilGrids 2.0, and climate features from NASA POWER. The compilation and its data card are maintained in the [India District Crop Dataset repository](https://github.com/priyanshupriyank04/india-district-crop-dataset). Its source description and limitations are included here because the crop outcome and environmental features come from different sources.

| Column | Meaning | Units or notes |
|---|---|---|
| `state`, `district` | Reported state and district names | Names follow source records and district boundaries |
| `year`, `season` | Agricultural year and season | Year is the starting year, such as 1997 for 1997–98 |
| `crop` | Crop with the largest sown area for the district-year-season | Observed historical choice, not a suitability label |
| `dominant_share` | Dominant crop share of reported seasonal area | Proportion from source compilation |
| `yield_t_per_ha` | Yield used by AgriSense | Missing when source is missing or its reported value exceeds 200 t/ha |
| `yield_source_t_per_ha` | Original compiled yield value | Preserved for inspection, including flagged high values |
| `yield_quality_flag` | AgriSense screening status | 45 source-missing and 19 values above 200 t/ha are flagged |
| `area_hectares` | Total seasonal area represented by the row | This is not the dominant crop's area |
| `rainfall_mm`, `annual_rainfall_mm` | Seasonal and annual precipitation estimates | NASA POWER derived values, not district gauge measurements |
| `temperature_c`, `humidity_pct` | Seasonal average climate features | NASA POWER estimates |
| `soil_ph` | Soil pH estimate at 0–30 cm | SoilGrids spatial average |
| `soil_nitrogen_g_per_kg` | Total soil nitrogen estimate at 0–30 cm | g/kg, not available nitrogen from a Soil Health Card |
| `centroid_lat`, `centroid_lon` | District representative point | Decimal degrees |

The 200 t/ha screen is an AgriSense quality flag. It preserves the compiled value in `yield_source_t_per_ha` and leaves `yield_t_per_ha` missing for model training. The threshold is a broad outlier screen and does not certify the remaining values. Do not multiply `yield_t_per_ha` by `area_hectares` to claim dominant-crop production because the area field is total seasonal area.

The compilation documents district-average soil and representative-point climate values. They do not capture within-district variation. Crop labels reflect historical planting choices shaped by agronomy, water, policy, markets and other factors. The app's random cross-validation is not suitable for estimating future or unseen-district performance.

The dataset repository identifies the compilation as CC BY 4.0 and documents source-specific terms. Credit the repository and underlying sources when redistributing or presenting the file. The original official crop source is the [Government of India district-wise season-wise crop production resource](https://data.gov.in/resource/district-wise-season-wise-crop-production-statistics-1997).

## `weather.csv`

This file contains 48 annual rows for eight Indian districts from 2010–2015. The locations are Ludhiana, Meerut, Jaipur, Mysuru, Coimbatore, Jorhat, Cuttack and Patna. Daily data comes from the [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api), based on ERA5 reanalysis. Latitude/longitude identify the requested locations. Maharashtra is excluded.

| Column | Meaning | Units or notes |
|---|---|---|
| `state`, `district`, `year` | Location and calendar year | District names match the crop compilation where available |
| `rainfall_mm` | Sum of daily precipitation for the calendar year | mm/year |
| `temperature_c`, `humidity_pct` | Mean of daily mean temperature and humidity | °C and percent |
| `latitude`, `longitude` | Requested point coordinates | Decimal degrees |

These values are gridded reanalysis estimates, not local station observations. The annual calendar-year summary can be joined with crop records only for matching state, district and year, with the calendar versus agricultural year distinction kept in mind.

## `soil.csv`

This file has 617 state-district combinations derived from the compiled SoilGrids 2.0 district-level estimates. It is not synthetic. Source rows are deduplicated by the state and district names. Maharashtra is excluded.

| Column | Meaning | Units or notes |
|---|---|---|
| `state`, `district` | Location keys | Match the crop compilation where names align |
| `soil_ph` | Soil pH estimate at 0–30 cm | SoilGrids spatial average |
| `soil_nitrogen_g_per_kg` | Total soil nitrogen estimate at 0–30 cm | g/kg, not available nitrogen |

This source compilation does not include phosphorus or potassium. Soil values are spatial district averages and are not field-level lab results.

## `market_prices.csv`

Synthetic demonstration records only. It has 2,304 monthly records across eight fictional market sites in Punjab, Uttar Pradesh, Rajasthan, Karnataka, Tamil Nadu, Assam, Odisha and Bihar, six commodities and January 2022–December 2025. Prices are INR per quintal with generated minimum, maximum and modal values. They are not AGMARKNET observations or current market quotes. District and market keys beginning with `DEMO-` are fictional identifiers. Maharashtra is excluded.
