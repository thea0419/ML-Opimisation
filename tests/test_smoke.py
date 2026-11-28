"""Smoke tests: data generation, dedupe, feature building, tiny training."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from challenger import ChallengerModel  # noqa: E402
from data_gen import generate  # noqa: E402
from features import (  # noqa: E402
    KEYS,
    add_features,
    build_panel,
    dedupe_final_version,
    make_supervised,
)


def test_data_gen_deterministic_and_versioned():
    a = generate(n_series=10, n_weeks=60, seed=7)
    b = generate(n_series=10, n_weeks=60, seed=7)
    pd.testing.assert_frame_equal(a, b)
    assert {"week", "resource_quantity", "plan_version", "version_seq"} <= set(a.columns)
    assert (a.groupby(KEYS + ["week"]).size() > 1).any()  # multiple versions exist


def test_dedupe_keeps_final_version():
    raw = generate(n_series=10, n_weeks=60, seed=7)
    deduped = dedupe_final_version(raw)
    finals = raw[raw["plan_version"] == "final"]
    merged = deduped.merge(finals[KEYS + ["week", "resource_quantity"]],
                           on=KEYS + ["week"], suffixes=("", "_final"))
    assert len(merged) == len(deduped)
    assert np.allclose(merged["resource_quantity"], merged["resource_quantity_final"])


def test_features_and_tiny_training():
    raw = generate(n_series=25, n_weeks=90, seed=7)
    panel = build_panel(dedupe_final_version(raw))
    feat = add_features(panel)
    sup = make_supervised(feat, horizons=range(1, 16))
    assert len(sup) > 0
    assert sup["target"].notna().all()
    model = ChallengerModel(params={"n_estimators": 30}).fit(sup)
    pred = model.predict_point(sup.head(50))
    assert pred.shape == (50,)
    assert (pred >= 0).all()
