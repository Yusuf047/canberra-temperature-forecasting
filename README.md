![Canberra Temperature Forecasting](docs/banner.svg)

# Canberra Temperature Forecasting

**Python · TensorFlow/Keras · scikit-learn · time series · LSTM and GRU**

How well can Canberra's daily maximum temperature be forecast for the next seven days from 30 days of local weather, and does a recurrent neural network earn its complexity?

**Answer:** the selected GRU has an average error of **2.62°C** on 2024 to 2026 data it never saw. That is 26% better than assuming tomorrow equals today, but **only about 1% better than ridge regression**.

![Forecast error by day ahead](reports/figures/error_by_day.png)

## Results

Test period: 1 January 2024 to 31 July 2026, 937 seven-day forecasts.

| Model | MAE (°C) | RMSE (°C) | R² |
| --- | --- | --- | --- |
| Same as today (persistence) | 3.56 | 4.66 | 0.548 |
| Seasonal average (climatology) | 2.84 | 3.65 | 0.724 |
| Ridge regression | 2.65 | 3.40 | 0.760 |
| **GRU, 64 units, 20% dropout** | **2.62** | **3.38** | **0.763** |

- The 95% interval for the GRU's error is 2.30 to 2.94°C, far wider than its lead over ridge regression.
- **Most of the skill is in the first two days.** By day seven the GRU is only 3% better than the seasonal average.
- **Do not use it for heat warnings.** Of 21 days that reached 35°C, the next-day forecast caught 2. Three days ahead it caught none.
- Changing the cell type, window, width, depth or dropout moved validation error by only 0.14°C across ten configurations.

![Average error by observed temperature](reports/figures/error_by_temperature.png)

## What I did

Individual project. I audited the data, designed the ten-configuration experiment so that each run changes one setting, kept the test period locked until the end, and analysed where the forecasts fail. I used an AI assistant heavily for code review and debugging, including checks for data leakage and the idea for the forecast-spread analysis. I ran the code and checked its suggestions against the results.

For this repository the notebook was refactored into a tested pipeline and re-run with a new random seed. The test error matched the original run (2.62°C both times). The seasonal and ridge baselines were added at this stage, and they changed the conclusion. That work was also AI-assisted.

## Skills shown

| Skill | Where to see it |
| --- | --- |
| Leakage-safe time-series design | `make_windows` and `fit_scalers` in [`src/pipeline.py`](src/pipeline.py), [tests](tests/test_pipeline.py) |
| Controlled experiments | [`validation_experiments.csv`](reports/validation_experiments.csv) |
| Choosing baselines that challenge the model | [`test_metrics.csv`](reports/test_metrics.csv) |
| Finding where a model is unsafe to use | [`heat_day_detection.csv`](reports/heat_day_detection.csv), [`day1_error_by_band.csv`](reports/day1_error_by_band.csv) |
| Uncertainty for correlated data | Moving-block bootstrap in [`src/pipeline.py`](src/pipeline.py) |

## Data

6,056 daily records for Canberra, 1 January 2010 to 31 July 2026, with nine weather measurements and no gaps. **The file is not included**, because it was supplied without a named source. Its variable names match the Queensland Government's SILO climate database. See [`data/README.md`](data/README.md).

## Method

1. Add sine and cosine terms for the time of year.
2. Split by date: train 2010 to 2021, validate 2022 to 2023, test 2024 onwards.
3. Fit scalers on the earlier period only, then cut 30-day or 60-day windows.
4. Predict all seven days at once, which avoids feeding forecasts back into the model.
5. Pick the configuration on validation error, then day-seven error, then size.
6. Retrain on 2010 to 2023 for a fixed number of epochs and score the test period once.

## Validation

- No date appears in two periods, and tests confirm that a window never sees its own target days.
- Baselines use the same 937 forecast dates.
- Calendar gaps, duplicate dates and missing values stop the run.

## Limitations

- Only local weather history is used. Real forecasts use atmospheric models and will be much better.
- The network favours safe, average values, so it misses extremes in both directions.
- One city and one test period. The final model was trained with one seed.
- The 2024 to 2026 results informed this write-up, so any further tuning would need new test data.

## Run it

Try the pipeline on made-up weather first:

```bash
git clone https://github.com/Yusuf047/canberra-temperature-forecasting.git
cd canberra-temperature-forecasting
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python evaluate.py --synthetic --epochs 1     # under a minute
```

Tested on Python 3.13. No API keys are needed. To run the checks:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m ruff check .
```

With your own `data/canberra_daily.csv`, run `python evaluate.py`. The full search took about 30 minutes on two CPU cores.

## Files

| Path | Purpose |
| --- | --- |
| `src/pipeline.py` | Loading, windows, models, baselines, metrics |
| `evaluate.py` | Experiments, selection and final test |
| `reports/` | Saved metrics and figures |
| `docs/methodology.md` | Design choices in more detail |

## Licence

The code is released under the [MIT licence](LICENSE).

This is a postgraduate coursework project, not an operational forecast.
