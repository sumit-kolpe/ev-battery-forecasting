# EV Battery Forecasting

[![CI](https://github.com/sumit-kolpe/ev-battery-forecasting/actions/workflows/ci.yml/badge.svg)](https://github.com/sumit-kolpe/ev-battery-forecasting/actions/workflows/ci.yml)

This project turns 98 million raw sensor readings from 7 electric cars into two forecasts. One predicts battery temperature 5 minutes ahead, so a car could start cooling early. The other predicts how much battery the rest of a trip will use.

![Forecast improvement on unseen cars](reports/figures/unseen_cars.png)

## Results

| Question | Result |
|---|---|
| Can battery temperature be forecast 5 minutes ahead? | XGBoost cuts error by 45% against assuming no change, from 0.57 to 0.32 °C (95% interval 38% to 51%). |
| Does it work on a car it has never seen? | Yes on average. Error is 37% lower across all 7 cars, although the gain on one car (CUP5) is uncertain. |
| How sure is each forecast? | The 90% prediction intervals contain 93% of test readings. |
| Can it warn of fast heating? | It catches 72 of 89 heat-ups of 1 °C or more. About half of its alarms are false. |
| What drives energy use? | Cold. The median trip uses 44% more battery below 0 °C than above 20 °C. |
| Can trip energy be forecast after 5 minutes? | Only partly. Lasso error is 10% lower than using the average, and 4% lower than using outside temperature alone. |

## What I checked

**New cars.** A test on later trips from the same cars can look good because the model already knows those cars. I also trained on six cars and forecast the seventh, seven times over. The gain falls from 45% to 37% but holds.

**Old readings.** The cars report battery temperature in bursts, so the latest reading is often minutes old. "No change" is a weaker rival in those moments. With a reading from the last minute the gain is 33%, and it grows to 53% when the reading is 5 to 10 minutes old.

![Improvement by age of the last reading](reports/figures/reading_age.png)

**Looking ahead.** Features use only data from before the forecast. The sensor spike filter looks backwards only, and a test overwrites the future of a trip to confirm that the features do not change.

**Alarms as events.** One heat-up spans many rows, so row-level scores can mislead. Alarms are also counted per heat-up.

| Alarm | PR-AUC | Heat-ups caught | False alarms |
|---|---:|---:|---:|
| Speed rule | 0.48 | 59 of 89 | 72 of 131 |
| XGBoost forecast | 0.69 | 72 of 89 | 75 of 147 |

## Model comparison

Battery temperature on each car's latest trips, which no model saw during training. The test set has 1,820 forecasts.

| Model | Mean error | Lower than no change |
|---|---:|---:|
| No change | 0.573 °C | |
| Ridge regression | 0.449 °C | 22% |
| LSTM autoencoder | 0.317 °C | 45% |
| **XGBoost** | **0.316 °C** | **45%** |

XGBoost and the LSTM are tied. I use XGBoost because it trains in seconds and needs no sequence data.

![One test trip](reports/figures/example_trip.png)

## How it works

```mermaid
flowchart LR
    A[98M raw readings] --> B[DuckDB<br/>10-second rows]
    B --> C[Clean and split<br/>into 2,389 trips]
    C --> D[Temperature<br/>forecast]
    C --> E[Energy<br/>forecast]
    D --> F[Intervals<br/>and alarm]
```

| Path | Contents |
|---|---|
| `evbattery/pipeline.py` | Download, DuckDB aggregation, cleaning and trip detection |
| `evbattery/features.py` | Model tables built only from past data |
| `evbattery/thermal.py` | Temperature models, unseen-car test, intervals and alarm |
| `evbattery/energy.py` | Energy models, temperature effect and driving styles |
| `evbattery/lstm.py` | LSTM autoencoder comparison |
| `notebooks/` | Walkthrough with charts |
| `reports/` | Saved results and figures |
| `tests/` | Pipeline, leakage and result checks |

## Run it

Python 3.11 or newer. The cleaned data is included, so the models run without the raw download.

```bash
git clone https://github.com/sumit-kolpe/ev-battery-forecasting.git
cd ev-battery-forecasting
pip install -r requirements.txt

python -m evbattery.thermal      # about 1 minute
python -m evbattery.energy
python -m evbattery.figures
pytest
```

To rebuild the data from the 98 million raw readings, run `python -m evbattery.pipeline`. It downloads about 620 MB. To include the LSTM, first run `pip install -r requirements-lstm.txt`.

## Limits

- Seven cars of two closely related models. The CUPRA Borns were only recorded in one winter.
- The cars log battery percentage and no energy in kWh, so energy use is battery % per 100 km on trips of at least 5 km.
- Forecasts can only be scored when a battery reading exists 5 minutes later, which is a small share of driving time.
- In the unseen-car test, XGBoost settings were tuned once on training trips from all seven cars.
- The links between temperature, speed and energy are associations, not proof of cause.

## Background

This repository extends an earlier [course project](https://github.com/sumit-kolpe/EV-Energy-and-Thermal-Monitoring) on the same dataset. The code here is a new implementation with added tests on unseen cars, prediction intervals, event-level alarms and stricter leakage checks.

Data comes from the TUM Electric Vehicle UDS Dataset (Schreiber et al., 2026) under CC BY-NC 4.0. See [`data/README.md`](data/README.md) for the source and terms.

## Author

Sumit Kolpe, MS in Data Science and AI, University of Pennsylvania
