"""Rolling-origin backtest: seasonal-naive vs Prophet (champion) vs
LightGBM global model (challenger).

No random splits anywhere: at each cutoff, models train only on data up to
the cutoff and are scored on future weeks. Metrics: WAPE, MAE, bias
(signed, % of actual volume), reported per horizon (15w / 52w focus) and
per segment (service type; dense vs intermittent series).

The champion (Prophet) is capped at the top-40 dense series for runtime;
the challenger is therefore reported both on all series and on that same
subset for a like-for-like comparison.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from champion import MAX_CHAMPION_SERIES, champion_forecast, seasonal_naive, top_dense_series
from challenger import ChallengerModel
from features import KEYS, add_features, build_panel, dedupe_final_version, make_supervised

HORIZONS = [15, 52]
CUTOFF_WEEKS = [91, 104, 117]  # week indices into the panel (0-based from start)


def metrics(df: pd.DataFrame) -> dict:
    y, yhat = df["y"].to_numpy(dtype=float), df["yhat"].to_numpy(dtype=float)
    denom = np.abs(y).sum()
    return dict(
        n=len(df),
        WAPE=float(np.abs(y - yhat).sum() / denom) if denom else np.nan,
        MAE=float(np.abs(y - yhat).mean()),
        bias_pct=float((yhat - y).sum() / denom * 100) if denom else np.nan,
    )


def run_backtest(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    panel = build_panel(dedupe_final_version(raw))
    feat = add_features(panel)
    sup = make_supervised(feat, horizons=range(1, 53))
    weeks_sorted = np.sort(panel["week"].unique())
    champ_keys = top_dense_series(panel, MAX_CHAMPION_SERIES)
    champ_key_set = set(map(tuple, champ_keys[KEYS].astype(str).to_numpy()))

    # segment label per series: intermittent if zero-share >= 0.3
    zero_share = (panel.groupby(KEYS)["resource_quantity"]
                  .apply(lambda s: (s == 0).mean()).rename("zs").reset_index())
    seg_map = {tuple(r[k] for k in KEYS): ("intermittent" if r["zs"] >= 0.3 else "dense")
               for _, r in zero_share.iterrows()}

    records = []
    for ci in CUTOFF_WEEKS:
        cutoff = pd.Timestamp(weeks_sorted[ci])
        train = sup[sup["week"] <= cutoff]
        test = sup[(sup["week"] == cutoff) & (sup["horizon"].isin(HORIZONS))]
        print(f"cutoff {cutoff.date()}: train rows={len(train):,}, test rows={len(test):,}")

        # --- challenger (all series) ---
        model = ChallengerModel().fit(train)
        pred = test[KEYS + ["target_week", "horizon", "target"]].copy()
        pred["yhat"] = model.predict_point(test)
        pred["model"] = "challenger_lgbm"
        records.append(pred.rename(columns={"target": "y"}))

        # --- seasonal naive (all series) ---
        for h in HORIZONS:
            sn = seasonal_naive(panel, cutoff, h)
            actual = test[test["horizon"] == h][KEYS + ["target"]]
            m = sn.merge(actual, on=KEYS, how="inner")
            m = m.rename(columns={"resource_quantity": "y"}) if "resource_quantity" in m else m
            m["y"] = m["target"]
            m["target_week"] = m["week"]
            m["model"] = "seasonal_naive"
            records.append(m[KEYS + ["target_week", "horizon", "y", "yhat", "model"]])

        # --- champion Prophet (top dense subset, cached per cutoff) ---
        cache_path = f"outputs/cache_champion_{cutoff.date()}.csv"
        try:
            champ = pd.read_csv(cache_path, parse_dates=["week"])
            print(f"  champion: loaded cache {cache_path} ({len(champ)} rows)")
        except FileNotFoundError:
            champ = champion_forecast(panel, champ_keys, cutoff, HORIZONS)
            champ.to_csv(cache_path, index=False)
        if len(champ):
            actual = test[KEYS + ["horizon", "target"]]
            m = champ.merge(actual, on=KEYS + ["horizon"], how="inner")
            m["y"] = m["target"]
            m["target_week"] = m["week"]
            m["model"] = "champion_prophet"
            records.append(m[KEYS + ["target_week", "horizon", "y", "yhat", "model"]])

    res = pd.concat(records, ignore_index=True)
    res["in_champion_subset"] = [
        tuple(str(v) for v in row) in champ_key_set
        for row in res[KEYS].to_numpy()
    ]
    res["segment"] = [seg_map.get(tuple(str(v) for v in row), "dense")
                      for row in res[KEYS].to_numpy()]

    # headline table: per model x horizon (challenger also on champion subset)
    rows = []
    for (model_name, h), g in res.groupby(["model", "horizon"]):
        rows.append(dict(model=model_name, horizon=h, scope="all_series", **metrics(g)))
    sub = res[(res["model"] == "challenger_lgbm") & res["in_champion_subset"]]
    for h, g in sub.groupby("horizon"):
        rows.append(dict(model="challenger_lgbm", horizon=h,
                         scope="champion_subset", **metrics(g)))
    headline = pd.DataFrame(rows).sort_values(["horizon", "model", "scope"])

    # per-segment table
    seg_rows = []
    for (model_name, h, seg), g in res.groupby(["model", "horizon", "segment"]):
        seg_rows.append(dict(model=model_name, horizon=h, segment=seg, **metrics(g)))
    for (model_name, h, svc), g in res.groupby(["model", "horizon", "service_type"]):
        seg_rows.append(dict(model=model_name, horizon=h, segment=f"service:{svc}", **metrics(g)))
    by_segment = pd.DataFrame(seg_rows).sort_values(["horizon", "model", "segment"])
    return headline, by_segment


def main() -> None:
    raw = pd.read_csv("outputs/raw_demand.csv", parse_dates=["week"])
    headline, by_segment = run_backtest(raw)
    headline.to_csv("outputs/metrics.csv", index=False)
    by_segment.to_csv("outputs/metrics_by_segment.csv", index=False)
    pd.set_option("display.width", 160)
    print("\n=== Headline metrics (rolling-origin backtest) ===")
    print(headline.round(3).to_string(index=False))
    print("\n=== Per-segment metrics ===")
    print(by_segment.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
