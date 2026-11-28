"""Panel building and feature engineering.

Steps:
  1. Dedupe plan versions -> keep the final version per (series, week).
  2. Build a complete weekly panel per series. Weeks absent from the raw
     data are flagged (`is_missing_week`) and filled with 0 for modelling,
     so "true zero demand" stays distinguishable from "no data".
  3. Features per (series, origin week t), using only data up to t:
       lags 1/2/4/13/26/52, rolling mean/std (4/13/26w, shifted),
       calendar (week-of-quarter, quarter-end flag, week-of-year sin/cos),
       expanding series stats (mean, CV, zero-share),
       categorical keys (region, az, service_type, resource_type, business).
  4. Supervised dataset for direct multi-horizon forecasting: one row per
     (series, origin, horizon) with target = value at origin + horizon.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

KEYS = ["region", "az", "service_type", "resource_type", "business_l1"]
LAGS = [1, 2, 4, 13, 26, 52]
ROLL_WINDOWS = [4, 13, 26]
CAT_COLS = KEYS + ["unit"]


def dedupe_final_version(raw: pd.DataFrame) -> pd.DataFrame:
    """Keep only the final plan version per (series, week)."""
    raw = raw.sort_values("version_seq")
    deduped = raw.drop_duplicates(subset=KEYS + ["week"], keep="last")
    return deduped.drop(columns=["plan_version", "version_seq"]).reset_index(drop=True)


def build_panel(deduped: pd.DataFrame) -> pd.DataFrame:
    """Complete weekly panel per series from its first observed week."""
    deduped = deduped.copy()
    deduped["week"] = pd.to_datetime(deduped["week"])
    all_weeks = pd.date_range(deduped["week"].min(), deduped["week"].max(), freq="W-MON")
    frames = []
    for key_vals, g in deduped.groupby(KEYS, sort=False):
        g = g.set_index("week").sort_index()
        start = g.index.min()
        idx = all_weeks[all_weeks >= start]
        g = g.reindex(idx)
        g["is_missing_week"] = g["resource_quantity"].isna().astype(int)
        g["resource_quantity"] = g["resource_quantity"].fillna(0.0)
        for col, val in zip(KEYS, key_vals):
            g[col] = val
        g["unit"] = g["unit"].ffill().bfill()
        g.index.name = "week"
        frames.append(g.reset_index())
    panel = pd.concat(frames, ignore_index=True)
    return panel.sort_values(KEYS + ["week"]).reset_index(drop=True)


def add_features(panel: pd.DataFrame) -> pd.DataFrame:
    df = panel.sort_values(KEYS + ["week"]).copy()
    grp = df.groupby(KEYS, sort=False)["resource_quantity"]

    for lag in LAGS:
        df[f"lag_{lag}"] = grp.shift(lag)
    for w in ROLL_WINDOWS:
        df[f"roll_mean_{w}"] = grp.transform(lambda s: s.shift(1).rolling(w, min_periods=1).mean())
        df[f"roll_std_{w}"] = grp.transform(lambda s: s.shift(1).rolling(w, min_periods=2).std())
    # expanding series stats (past only, via shift)
    df["series_mean"] = grp.transform(lambda s: s.shift(1).expanding(min_periods=1).mean())
    df["series_std"] = grp.transform(lambda s: s.shift(1).expanding(min_periods=2).std())
    df["series_cv"] = df["series_std"] / df["series_mean"].replace(0, np.nan)
    df["zero_share"] = grp.transform(
        lambda s: (s.shift(1) == 0).expanding(min_periods=1).mean())
    df["last_value"] = grp.shift(1)

    iso_week = df["week"].dt.isocalendar().week.astype(int)
    df["week_of_quarter"] = (iso_week - 1) % 13 + 1
    df["is_quarter_end"] = (df["week_of_quarter"] >= 12).astype(int)
    df["woy_sin"] = np.sin(2 * np.pi * iso_week / 52.0)
    df["woy_cos"] = np.cos(2 * np.pi * iso_week / 52.0)
    df["month"] = df["week"].dt.month

    for col in CAT_COLS:
        df[col] = df[col].astype("category")
    return df


FEATURE_COLS = (
    [f"lag_{l}" for l in LAGS]
    + [f"roll_mean_{w}" for w in ROLL_WINDOWS]
    + [f"roll_std_{w}" for w in ROLL_WINDOWS]
    + ["series_mean", "series_std", "series_cv", "zero_share", "last_value",
       "week_of_quarter", "is_quarter_end", "woy_sin", "woy_cos", "month",
       "is_missing_week", "horizon"]
    + CAT_COLS
)


def make_supervised(feat: pd.DataFrame, horizons: range = range(1, 53)) -> pd.DataFrame:
    """Direct multi-horizon dataset: target = resource_quantity at origin+h."""
    df = feat.sort_values(KEYS + ["week"]).copy()
    grp = df.groupby(KEYS, sort=False)["resource_quantity"]
    out = []
    for h in horizons:
        part = df.copy()
        part["horizon"] = h
        part["target"] = grp.shift(-h)
        part["target_week"] = part.groupby(KEYS, sort=False)["week"].shift(-h)
        out.append(part)
    sup = pd.concat(out, ignore_index=True)
    sup = sup.dropna(subset=["target"]).reset_index(drop=True)
    return sup
