# StockSense: from demand forecast to order quantity

**A probabilistic demand forecasting and replenishment system on real Walmart (M5) data. It turns daily forecasts into weekly order quantities and proves, in a day-by-day simulation, that it holds less stock and loses fewer sales than a simple baseline.**

> On 3,049 products in store CA_1, over 7 rolling backtest folds (Nov 2015 to May 2016), a LightGBM order-up-to policy cut **total inventory cost by 7.0%** and **average stock held by 17.1%** versus a seasonal-naive policy delivering the same fill rate. At the same 95% service target it delivered a **97.3% fill rate vs 95.6%** for **24.6% lower cost**.

`[Live demo](https://stocksense-cw4mhr3rtk98tbtgkjggt7.streamlit.app/)` · Python · LightGBM · NumPy/pandas · Streamlit · Plotly · pytest · Docker · GitHub Actions

![Overview page](docs/screenshots/overview.png)

---

## Results

### Forecast accuracy (in-stock days, all 3,049 products, 196 test days)

| Model | WAPE | vs seasonal naive | Bias |
|---|---|---|---|
| Seasonal naive (baseline) | 0.866 | – | −2.4% |
| Moving average 28 days | 0.715 | −17.4% | −4.5% |
| TSB (intermittent demand) | 0.719 | −17.0% | −0.9% |
| **LightGBM global model (Tweedie)** | **0.691** | **−20.2%** | **−0.5%** |

- LightGBM beats the strongest simple baseline (28-day moving average) by 2.4 WAPE points; the 95% bootstrap CI is 2.1 to 2.8 points.
- It wins in every category and demand class (slow movers are a tie). On festival days its lead over the moving average widens to 5.4% (0.694 vs 0.734).
- The P90 forecast is well calibrated: 90.8% of actual days fall at or below it.
- **The honest trade-off:** scored against *recorded sales on every day*, LightGBM's WAPE (0.822) is worse than the moving average (0.750). About 16% of item-days look like empty shelves (long zero runs that are improbable for the item's normal sales rate). On those days LightGBM still predicts demand. That is the right target for ordering, but it counts as error against sales of zero. The app shows both views.

### Inventory simulation (6 folds, 3-day lead time, weekly review, lost sales)

| Policy at 95% target | Total cost | Fill rate | Stockout days | Avg stock value / item |
|---|---|---|---|---|
| Seasonal naive + fixed safety stock | $42,362 | 95.6% | 2.08% | $47.99 |
| **LightGBM + normal safety stock** | **$31,947** | **97.3%** | **1.22%** | **$47.53** |
| LightGBM + calibrated quantile (split-conformal) | $34,508 | 96.9% | 1.47% | $48.63 |
| Oracle (perfect foresight) | $4,305 | 100% | 0% | $13.38 |

- **At equal fill rate** (the naive cost read off its own cost-vs-service curve), the best LightGBM policy saves **7.0% of cost and 17.1% of stock value**.
- **The saving holds up when the assumptions change.** It is 21–26% across lead times of 1 to 7 days, and 18–30% across lost-sale costs of 15% to 60% of price (same-target comparison).
- **A surprising result:** the more sophisticated conformal safety stock did *not* beat a plain normal-approximation safety stock here. Both were calibrated on one 28-day fold, which is a small sample for 10-day error quantiles.
- With these costs the cost-optimal service level (newsvendor critical ratio) is about 98.4%, so cost keeps falling as the target rises across most of the range.

### Feature ablation (LightGBM WAPE change when a group is removed)

| Fold | Festival features | Price & promo | Lags & rolling stats |
|---|---|---|---|
| Thanksgiving (cut-off 2015-11-08) | +1.1% (+1.2% on festival days) | −0.2% | +5.4% |
| Christmas (cut-off 2015-12-06) | +2.4% (+3.5% on festival days) | −0.5% | +6.0% |
| Final M5 window (cut-off 2016-04-24) | −0.2% | +0.1% | +4.1% |

The festival features earn their place in holiday periods and are neutral otherwise. Price features add nothing in this store, where M5 prices rarely change.

---

## How it works

```
M5 CSVs + calendar config ─► validation, demand classes, empty-shelf masking
   ─► leak-free features (every feature ≥ 14 days old) ─► baselines + LightGBM (mean, P10/P50/P90)
   ─► 7-fold rolling backtest, weekly forecast origins ─► order-up-to simulator, 4 policies ─► Streamlit app
```

1. **Data** (`src/stocksense/data`): M5 sales are loaded into a wide (series × day) panel with prices and calendar. Hard validation checks fail the run if they break. Each product gets a demand class (Syntetos–Boylan ADI/CV²) and a velocity class. Runs of zero sales that a Poisson process at the item's usual rate would almost never produce (`rate × run length > 7`) are flagged as probable empty shelves and **excluded from training**, so the model learns demand rather than availability.
2. **Features** (`src/stocksense/features`): lags 14–364, rolling means/std over 7–112 days, zero share, and a short-vs-long trend. Price level and changes, SNAP days, calendar, and **festival countdowns** (days to/since the next event, intensity, pre-event ramp) come from a pluggable calendar file. `configs/calendar_us.yaml` is used for M5. `configs/calendar_india.yaml` (Diwali, Holi, Eid, Dussehra, Pongal, Onam …) drops in with a one-line config change. **No feature uses data newer than 14 days**, and a unit test tampers with recent sales to prove it. One model per fold therefore serves every horizon from 1 to 14 days.
3. **Models** (`src/stocksense/models`):
   - Baselines: seasonal naive, 28-day moving average, and TSB for intermittent demand.
   - Main model: one global LightGBM Tweedie model across all products, retrained every 28 days.
   - Uncertainty: LightGBM quantile models for P10/P50/P90.
4. **Backtest** (`src/stocksense/evaluation`): 7 contiguous 28-day folds, each training on the previous 18 months.
   - Forecasts are issued weekly inside each test window, the way a planner would use them.
   - Metrics: WAPE, MASE, bias, pinball loss and coverage.
   - Breakdowns: by fold, category, demand class, velocity and festival vs normal days.
   - Bootstrap confidence intervals, a feature-group ablation, and LightGBM TreeSHAP explanations.
5. **Inventory** (`src/stocksense/inventory`): a vectorised day-by-day simulator with periodic review, lead time and lost sales. Each policy sets an order-up-to level for the next lead time + review period (10 days) using only information available on the review day:
   - seasonal naive plus safety stock from recent sales variability;
   - LightGBM plus normal safety stock from past daily errors;
   - LightGBM plus a split-conformal quantile of past 10-day errors, shrunk toward the demand-class pooled quantile;
   - an oracle with perfect foresight, as the lower bound.
6. **App** (`streamlit_app.py`, `app/`): overview, forecast explorer, order planner (live simulation for any product, with sliders for service level, lead time and costs), policy comparison, and model report.

Screenshots: [forecast explorer](docs/screenshots/forecast.png) · [order planner](docs/screenshots/planner.png) · [policy comparison](docs/screenshots/policy.png) · [model report](docs/screenshots/report.png)

## Run it

```bash
pip install -r requirements-pipeline.txt
# put calendar.csv, sales_train_evaluation.csv, sell_prices.csv from Kaggle M5 into data/raw/
make smoke       # 1-minute end-to-end check on one category
make pipeline    # full run (~45 min on 2 CPU cores; ~25 min without the ablation), writes app_data/
make test        # 23 tests: leakage, metrics, simulator invariants, every app page renders
make app         # streamlit run streamlit_app.py
```

After changing cost assumptions in `configs/costs.yaml`, run `python -m stocksense.refresh`. It re-scores and re-simulates from the saved forecasts in about a minute, with no retraining.

**Scale:** set `scope.stores: null` in `configs/base.yaml` to run all 10 stores (30,490 series; plan for ~32 GB RAM).

## Deploy (Streamlit Community Cloud)

1. Push this repo to GitHub. `app_data/` (16 MB of precomputed results) is committed, so the app needs no training or raw data.
2. Go to share.streamlit.io → **New app** → pick the repo, branch `main`, main file `streamlit_app.py`.
3. Deploy. `requirements.txt` contains only the app's dependencies (no LightGBM), so the build is fast.

To run with Docker instead: `docker build -t stocksense . && docker run -p 8501:8501 stocksense`.

## Assumptions and limitations

- M5 has no costs, so these are stated assumptions in `configs/costs.yaml`: holding 25% of price per year, a lost sale costs 30% of price, 3-day lead time, weekly review. The sensitivity analysis shows the conclusion survives changes to them.
- Recorded sales are not true demand. Masking empty-shelf days is a heuristic, and the simulator still uses recorded sales as demand, which is conservative for the LightGBM policies.
- Single store by default; no supplier constraints (minimum order quantities, case packs, shelf capacity).
- Indian festival dates in `calendar_india.yaml` follow lunar calendars and can vary by region by a day; verify them against your state's gazetted list.

## Repository layout

```
configs/            base.yaml, costs.yaml, calendar_us.yaml, calendar_india.yaml, smoke.yaml
src/stocksense/
  data/             load.py (wide panel), quality.py (validation, demand classes, stockout flags)
  features/         build.py (leak-free features), calendar.py (festival features)
  models/           baselines.py (naive, MA, TSB), lgbm.py (Tweedie + quantile, SHAP)
  evaluation/       backtest.py (rolling folds), metrics.py, report.py (scorecards)
  inventory/        simulator.py, policies.py, context.py
  run.py            full pipeline       refresh.py   re-score / re-simulate without retraining
app/                Streamlit views + data access
app_data/           precomputed results the app reads (committed)
tests/              pytest suite
```

Data: [M5 Forecasting – Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy) (Walmart, via Kaggle).
