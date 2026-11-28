"""Final training on full history + 52-week forecast output.

Trains the challenger (two-stage point model + quantile models) on all
available supervised rows, then forecasts the next 52 weeks for every
series from the last observed week. Output is optimizer-ready: grain keys,
unit, week, horizon, point forecast and q10/q50/q90 interval.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from challenger import ChallengerModel
from features import KEYS, add_features, build_panel, dedupe_final_version, make_supervised


def main() -> None:
    raw = pd.read_csv("outputs/raw_demand.csv", parse_dates=["week"])
    panel = build_panel(dedupe_final_version(raw))
    feat = add_features(panel)
    sup = make_supervised(feat, horizons=range(1, 53))

    print(f"training challenger on {len(sup):,} supervised rows ...")
    model = ChallengerModel().fit(sup, with_quantiles=True)

    last_week = panel["week"].max()
    origins = feat[feat["week"] == last_week].copy()
    frames = []
    for h in range(1, 53):
        part = origins.copy()
        part["horizon"] = h
        part["week"] = last_week + pd.Timedelta(weeks=h)
        frames.append(part)
    future = pd.concat(frames, ignore_index=True)

    future["yhat"] = model.predict_point(future)
    quants = model.predict_quantiles(future)
    future = pd.concat([future, quants], axis=1)
    # keep intervals coherent around the point forecast
    future["yhat_lower"] = np.minimum(future["q10"], future["yhat"])
    future["yhat_upper"] = np.maximum(future["q90"], future["yhat"])

    out = future[KEYS + ["unit", "week", "horizon", "yhat", "q50",
                         "yhat_lower", "yhat_upper"]].sort_values(KEYS + ["horizon"])
    out.to_csv("outputs/forecast.csv", index=False)
    print(f"wrote outputs/forecast.csv: {len(out):,} rows "
          f"({out.groupby(KEYS).ngroups} series x 52 horizons), "
          f"from {out['week'].min().date()} to {out['week'].max().date()}")


if __name__ == "__main__":
    main()
