# Demand Forecasting: LightGBM Global Model vs Prophet (Champion/Challenger)

**Honest labeling:** this is a personal project built on **synthetic data**.
The data schema mirrors — in generic form only — a cloud resource-demand
planning dataset (demand lines at region × AZ × service × resource-type
grain, target = resource quantity). All region/AZ/service/business names
are invented generics (`Region-A`, `AZ-1`, `compute`, `Business-1`, ...).
No real company data or identifiers are used anywhere in this project.

## What it does

Forecasts weekly resource demand at two horizons — **15 weeks**
(operational allocation) and **52 weeks** (procurement / capacity
planning) — and compares three approaches under a rolling-origin backtest:

| Model | Role |
|---|---|
| Seasonal naive | baseline (value 52 weeks before target week) |
| Prophet, per series | **champion** (incumbent approach) |
| LightGBM global model | **challenger** (all series pooled, direct multi-horizon) |

The challenger uses a two-stage point forecast for intermittent demand —
P(demand > 0) × E[demand \| demand > 0] — and quantile models
(q10/q50/q90) for prediction intervals.

## How to run

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
./run_all.sh            # data gen -> backtest -> final train + forecast
.venv/bin/python -m pytest tests/ -q
```

Outputs land in `outputs/`:

- `raw_demand.csv` — synthetic demand lines (with plan versions)
- `metrics.csv` — headline backtest metrics (WAPE / MAE / bias per model × horizon)
- `metrics_by_segment.csv` — per-segment breakdown (service type; dense vs intermittent)
- `forecast.csv` — final 52-week forecast per series, optimizer-ready
  (grain keys, unit, week, horizon, point forecast, q50, lower/upper interval)

## Architecture

```
src/data_gen.py       seeded synthetic data: 156 weeks, ~320 series,
                      trends, quarterly planning-cycle + annual seasonality,
                      intermittent series, one-off spikes, cold-start series,
                      multiple plan versions per period
src/features.py       dedupe to final plan version -> complete weekly panel
                      (missing weeks flagged, filled 0) -> lag / rolling /
                      calendar / expanding-series features -> direct
                      multi-horizon supervised dataset (h = 1..52)
src/champion.py       Prophet per series (top-40 dense series cap) +
                      seasonal-naive baseline
src/challenger.py     global LightGBM: classifier x regressor point model,
                      quantile models for intervals
src/backtest.py       rolling-origin evaluation at 3 cutoffs, no random
                      splits; WAPE / MAE / bias per horizon and segment
src/train_predict.py  final training on full history + 52-week forecast
```

Key design decisions:

- **Forecast at the optimizer's grain** (region × AZ × service × resource
  type), so no re-aggregation mismatch downstream.
- **Global model over per-series models**: most series are sparse or
  intermittent; pooling lets them borrow strength via categorical and
  series-level features. Per-series Prophet cannot do this and is slow at
  scale — hence the champion's documented top-40 cap.
- **Direct multi-horizon** (`horizon` as a feature) instead of recursive
  forecasting, avoiding error compounding at h = 52.
- **WAPE + bias**, not MAPE: WAPE is robust to zero-demand weeks; bias is
  reported separately because over- and under-forecasting have asymmetric
  downstream costs (over-procurement vs unmet demand).
- **Rolling-origin backtest only** — random splits would leak future
  information into training.

## Results

Reference run (seed 42; 320 series × 156 weeks; rolling-origin backtest at
3 cutoffs; full tables in `outputs/metrics.csv` and
`outputs/metrics_by_segment.csv`):

**Like-for-like comparison on the champion's top-40 dense-series subset:**

| Horizon | Model | WAPE | MAE | Bias |
|---|---|---|---|---|
| 15w | Prophet (champion) | 0.269 | 800.9 | −16.7% |
| 15w | LightGBM global (challenger) | **0.211** | 661.2 | −6.7% |
| 52w | Prophet (champion) | 0.245 | 797.9 | +11.7% |
| 52w | LightGBM global (challenger) | **0.205** | 692.3 | −11.3% |

**All 320 series (challenger vs seasonal-naive baseline):**

| Horizon | Model | WAPE | MAE | Bias |
|---|---|---|---|---|
| 15w | Seasonal naive | 0.434 | 344.6 | −3.7% |
| 15w | LightGBM global | **0.338** | 268.4 | −1.8% |
| 52w | Seasonal naive | 0.385 | 337.0 | −14.0% |
| 52w | LightGBM global | **0.326** | 286.1 | −9.3% |

Per-segment highlights: on dense series the challenger reaches WAPE
0.207 at both horizons; intermittent series are hard for every model
(challenger WAPE 1.085 at 15w / 0.805 at 52w, seasonal naive 1.251 /
0.796) — small absolute volumes make percentage errors explode, which is
exactly why WAPE is volume-weighted and why the two-stage
occurrence × size model matters. Prophet's bias swings from −16.7% at
15w to +11.7% at 52w on the subset, while the challenger stays within
about ±11% — for a downstream optimizer, that bias stability is worth
as much as the WAPE gap.

## Limitations & honest caveats

- Synthetic data: patterns are designed, not measured. Real demand has
  business-driven shocks (launches, migrations, pricing changes) that a
  generator cannot reproduce.
- The champion is capped at the top-40 dense series for runtime; the
  challenger is reported on that same subset for a fair comparison.
- No hierarchical reconciliation yet (AZ-level forecasts are not forced
  to sum to region totals) — noted as future work.
- Forecast intervals are marginal quantiles, not calibrated joint
  scenarios; a production system would calibrate coverage per segment.

## Interview talking points

- Why a global model beats per-series Prophet on sparse/intermittent
  demand (cross-learning, one training pipeline, consistent features).
- Why direct multi-horizon over recursive at h = 52.
- Why WAPE + bias over MAPE/RMSE for demand with zeros and asymmetric
  error costs.
- How forecast uncertainty should enter a downstream optimizer
  (safety margins / penalty calibration, not blind trust in point
  forecasts).
- Champion/challenger discipline: benchmark against the incumbent,
  promote only on backtested evidence, monitor forecast-vs-actual every
  cycle.
