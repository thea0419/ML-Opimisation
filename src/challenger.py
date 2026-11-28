"""Challenger model: one global LightGBM model across all series.

Design choices:
  * Global model (all series pooled, series identity as categorical
    features) so sparse/intermittent series borrow strength from similar
    ones — the main structural advantage over per-series Prophet.
  * Direct multi-horizon: `horizon` is a feature; one model serves
    h = 1..52. Evaluation focuses on h = 15 (operational) and h = 52
    (planning).
  * Two-stage point forecast for intermittency:
        P(demand > 0)  [classifier]  x  E[demand | demand > 0]  [regressor]
    The regressor trains on positive rows only, on log1p(target).
  * Quantile models (alpha = 0.1 / 0.5 / 0.9) on log1p(target) provide
    prediction intervals for the optimizer's safety margins.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from features import FEATURE_COLS

BASE_PARAMS = dict(
    n_estimators=400,
    learning_rate=0.05,
    num_leaves=63,
    min_child_samples=40,
    subsample=0.9,
    subsample_freq=1,
    colsample_bytree=0.9,
    random_state=42,
    n_jobs=-1,
    verbose=-1,
)


class ChallengerModel:
    def __init__(self, params: dict | None = None):
        self.params = {**BASE_PARAMS, **(params or {})}
        self.clf: lgb.LGBMClassifier | None = None
        self.reg: lgb.LGBMRegressor | None = None
        self.quantiles: dict[float, lgb.LGBMRegressor] = {}

    # ------------------------------------------------------------------ fit
    def fit(self, sup: pd.DataFrame, with_quantiles: bool = False) -> "ChallengerModel":
        X = sup[FEATURE_COLS]
        y = sup["target"].to_numpy(dtype=float)
        y_pos = (y > 0).astype(int)

        self.clf = lgb.LGBMClassifier(**self.params)
        self.clf.fit(X, y_pos)

        pos = y > 0
        self.reg = lgb.LGBMRegressor(**self.params)
        self.reg.fit(X[pos], np.log1p(y[pos]))

        if with_quantiles:
            for alpha in (0.1, 0.5, 0.9):
                q = lgb.LGBMRegressor(objective="quantile", alpha=alpha, **self.params)
                q.fit(X, np.log1p(y))
                self.quantiles[alpha] = q
        return self

    # -------------------------------------------------------------- predict
    def predict_point(self, sup: pd.DataFrame) -> np.ndarray:
        X = sup[FEATURE_COLS]
        p = self.clf.predict_proba(X)[:, 1]
        size = np.expm1(self.reg.predict(X))
        return np.clip(p * size, 0, None)

    def predict_quantiles(self, sup: pd.DataFrame) -> pd.DataFrame:
        X = sup[FEATURE_COLS]
        out = {}
        for alpha, model in self.quantiles.items():
            out[f"q{int(alpha * 100)}"] = np.clip(np.expm1(model.predict(X)), 0, None)
        return pd.DataFrame(out, index=sup.index)
