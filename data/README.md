# Data

This directory holds loading and formatting code. Wine-rating tables and climate extracts are not in the repository. The forecast reads local files from `datasets/world/` through `wineclimate/data/world/paths.py`.

## Sources

Historical wine ratings come from the publicly available Wine Enthusiast dataset:

<https://www.kaggle.com/datasets/christopheiv/winemagdata130k>

Climate series come from the NASA Earth Exchange Global Daily Downscaled Projections (NEX-GDDP-CMIP6) archive, ACCESS-CM2:

<https://nex-gddp-cmip6.s3.us-west-2.amazonaws.com/index.html#NEX-GDDP-CMIP6/ACCESS-CM2/>

The three emission pathways used here are SSP1-2.6, SSP2-4.5, and SSP5-8.5 (`ssp126`, `ssp245`, `ssp585`).

Additional expert ratings for the 2024–2025 vintages were collected from publicly accessible Wine Enthusiast review pages:

<https://www.wineenthusiast.com/>

The Kaggle file contains almost no reviews with a vintage after 2016. Ratings used for 2017–2020 validation and for 2024–2025 were taken from those public review pages, not from the static Kaggle dump.

## Preprocessing

Reviews are kept at the level of a published tasting note, then aggregated to country × province × variety × vintage year. The vintage year is the year named in the review title. The stored rating is the mean of reviews in that cell, with the review count retained.

Climate fields are monthly values from ACCESS-CM2, joined to the same region and then summarized over the local growing season. Growing-season months depend on hemisphere. In the local climate tables:

- `precipitation_month*` is mean daily precipitation (mm/day). Seasonal totals convert that daily mean by the number of days in each growing-season month.
- `rsds_month*` is surface downwelling shortwave radiation (W/m²), averaged over the growing season.
- `humidity_month*` is specific humidity (`huss`, kg/kg), averaged over the growing season.

Future growing-season series for the forecast years live in `region_climate_future_{ssp}.csv`. Historical rows joined to climate live in `winemag_dashboard_filtered_rows_with_climate_{ssp}.csv`. Optional local overlays add the later review years: `*_with_holdout.csv` for 2017–2020 and `*_with_holdout_2425.csv` for 2024–2025.

## Access restrictions

None of these tables are redistributed in this repository.

- The Kaggle Wine Enthusiast file is available from the dataset page above. Use it under that dataset’s terms.
- NEX-GDDP-CMIP6 is an open NASA archive. Download ACCESS-CM2 for the three scenarios above and follow the archive’s terms of use. Processed extracts stay local.
- Wine Enthusiast review pages are publicly readable in a browser. The site rate-limits or blocks repeated automated requests. Collected review tables stay local. This public repository does not include the collection scripts.
