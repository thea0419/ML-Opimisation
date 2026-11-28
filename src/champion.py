"""Champion model: Prophet, fit per series.

Prophet is the incumbent approach this project challenges. Fitting one
Prophet model per series does not scale to thousands of sparse series, so —
as in the real-world setup this mirrors — the champion is only run on the
top-N dense series by volume (documented cap, default 40). The challenger
(global LightGBM) is evaluated both on all series and on this same subset
for a like-for-like comparison.

Also provides the seasonal-naive baseline used by the backtest.
"""

from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
logging.getLogger("prophet").setLevel(logging.ERROR)

from features import KEYS  # noqa: E402

MAX_CHAMPION_SERIES = 40


def top_dense_series(panel: pd.DataFrame, n: int = MAX_CHAMPION_SERIES) -> pd.DataFrame:
    """Series keys of the top-N series by total volume with zero-share < 0.3."""
    stats = (panel.groupby(KEYS)["resource_quantity"]
             .agg(total="sum", zero_share=lambda s: (s == 0).mean())
             .reset_index())
    dense = stats[stats["zero_share"] < 0.3].nlargest(n, "total")
    return dense[KEYS].reset_index(drop=True)


def seasonal_naive(panel: pd.DataFrame, cutoff: pd.Timestamp, horizon: int) -> pd.DataFrame:
    """Forecast = value 52 weeks before target week; fallback = last value."""
    hist = panel[panel["week"] <= cutoff]
    target_week = cutoff + pd.Timedelta(weeks=horizon)
    ref_week = target_week - pd.Timedelta(weeks=52)
    ref = hist[hist["week"] == ref_week][KEYS + ["resource_quantity"]]
    last = (hist.sort_values("week").groupby(KEYS).tail(1)[KEYS + ["resource_quantity"]]
            .rename(columns={"resource_quantity": "last_value"}))
    out = last.merge(ref, on=KEYS, how="left")
    out["yhat"] = out["resource_quantity"].fillna(out["last_value"]).clip(lower=0)
    out["week"] = target_week
    out["horizon"] = horizon
    return out[KEYS + ["week", "horizon", "yhat"]]


def prophet_forecast_series(y: pd.Series, weeks: pd.Series, horizon: int) -> np.ndarray:
    """Fit Prophet on one series (history only) and forecast `horizon` weeks."""
    from prophet import Prophet

    df = pd.DataFrame({"ds": pd.to_datetime(weeks), "y": np.asarray(y, dtype=float)})
    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=False,
        daily_seasonality=False,
        uncertainty_samples=0,
    )
    model.add_seasonality(name="quarterly", period=13, fourier_order=3)
    model.fit(df)
    future = model.make_future_dataframe(periods=horizon, freq="W-MON")
    fc = model.predict(future)
    return np.clip(fc["yhat"].to_numpy()[-horizon:], 0, None)


def champion_forecast(panel: pd.DataFrame, series_keys: pd.DataFrame,
                      cutoff: pd.Timestamp, horizons: list[int]) -> pd.DataFrame:
    """Prophet forecasts for the given series at the given horizons."""
    max_h = max(horizons)
    rows = []
    hist = panel[panel["week"] <= cutoff]
    for _, kv in series_keys.iterrows():
        mask = np.ones(len(hist), dtype=bool)
        for col in KEYS:
            mask &= (hist[col].astype(str) == str(kv[col])).to_numpy()
        g = hist[mask].sort_values("week")
        if len(g) < 60:  # not enough history for a stable Prophet fit
            continue
        preds = prophet_forecast_series(g["resource_quantity"], g["week"], max_h)
        for h in horizons:
            row = {col: kv[col] for col in KEYS}
            row.update(week=cutoff + pd.Timedelta(weeks=h), horizon=h,
                       yhat=float(preds[h - 1]))
            rows.append(row)
    return pd.DataFrame(rows)
