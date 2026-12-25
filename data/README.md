# Data

The weather file is not included. It was supplied for the original project without naming its source or licence.

Its column names and definitions match the [SILO climate database](https://www.longpaddock.qld.gov.au/silo/) run by the Queensland Government, which is published under a Creative Commons Attribution 4.0 licence. The match has not been confirmed, and the weather station is not known, so results from a fresh SILO download may differ slightly.

Save your file as `data/canberra_daily.csv` with these columns:

| Column | Meaning |
| --- | --- |
| `Date` | yyyy-mm-dd, one row per day, no gaps |
| `max_temp`, `min_temp` | Daily temperature, °C. `max_temp` is the target |
| `daily_rain` | Rainfall, mm |
| `vp` | Vapour pressure, hPa |
| `radiation` | Solar exposure, MJ/m² |
| `rh_tmax`, `rh_tmin` | Relative humidity at the times of maximum and minimum temperature, % |
| `mslp` | Mean sea-level pressure, hPa |
| `evap_pan` | Class A pan evaporation, mm |

The periods in `src/pipeline.py` expect data from 2010-01-01 to 2026-07-31.
