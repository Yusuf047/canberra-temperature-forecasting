# Methodology

## Experiment design

Two baselines, one LSTM and one GRU, each use a 30-day window, 64 units, one layer and no dropout. Four more runs per family change one setting: window to 60 days, units to 128, layers to two, or dropout to 20%. Everything else is fixed: RMSprop at 0.001, batches of 32, up to 100 epochs, and early stopping after 25 epochs without improvement.

The wide GRU stopped at epoch 29 with its best result at epoch 4, so its score may understate what it can do.

## Selection rule

1. Keep every configuration within 0.05°C of the best validation error.
2. Of those, keep the ones within 0.02°C of the best day-seven error.
3. Take the smallest.

The gaps between configurations are small, so the tie-break matters more than the ranking.

## Baselines

- **Persistence:** every future day equals the last observed day.
- **Climatology:** the 2010 to 2023 average within seven calendar days of the target date.
- **Ridge regression:** all 30 days of all inputs, flattened, with a penalty of 10. The penalty was not tuned.

## Uncertainty

Neighbouring days are alike, so ordinary resampling would give intervals that are too narrow. The bootstrap resamples 30-day blocks.

## Why hot days are missed

Minimising squared error rewards cautious forecasts. By day seven the forecasts vary only 77% as much as real temperatures. A warning system would need a different target, such as the probability of exceeding a threshold.
