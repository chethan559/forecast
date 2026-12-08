"""Engine 1.1 options: early stopping, seed ensemble, steady-series hybrid. All off by default."""
import numpy as np
import pandas as pd
import pytest

from src import engine
from tests.conftest import synthetic_engine_config, synthetic_weekly

T = pd.Timestamp("2023-06-26")


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("v11")
    w = engine.prepare(synthetic_weekly(n_series=30, n_weeks=150), synthetic_engine_config(tmp))
    return tmp, w


def _train(tmp, w, **over):
    cfg = synthetic_engine_config(tmp, **over)
    origins = engine.training_origins(engine._training_start(cfg, w), T, cfg)
    cache = engine._cache(w, set(origins) | {T}, cfg, tmp)
    train, feats, cats = engine._training_frame(cache, origins, T, cfg, w[w["ds"] <= T])
    return cfg, train, feats


def test_default_is_one_booster_with_100_rounds(setup):
    tmp, w = setup
    cfg, train, feats = _train(tmp, w)
    b = engine.point_boosters(train, feats, cfg, T)
    assert list(b) == ["p50"] and b["p50"].num_trees() == 100


def test_num_boost_round_from_config(setup):
    tmp, w = setup
    cfg, train, feats = _train(tmp, w, lgbm={"num_boost_round": 30})
    assert engine.point_boosters(train, feats, cfg, T)["p50"].num_trees() == 30


def test_early_stopping_split_has_no_target_overlap(setup):
    tmp, w = setup
    cfg, train, feats = _train(tmp, w, lgbm={"early_stopping": {"enabled": True, "valid_weeks": 13,
                                                                "max_rounds": 200, "patience": 10}})
    fit_idx, valid_idx = engine.early_stopping_split(train["origin"], T, cfg)
    assert len(fit_idx) and len(valid_idx)
    assert train["target_date"].iloc[fit_idx].max() < train["target_date"].iloc[valid_idx].min()
    assert train["target_date"].iloc[valid_idx].max() <= T
    rounds = engine.point_rounds(train, feats, cfg, T)
    assert 1 <= rounds <= 200


def test_seed_ensemble_saves_and_loads(setup, tmp_path):
    tmp, w = setup
    over = {"lgbm": {"seeds": [0, 1, 2], "num_boost_round": 20,
                     "params": {"feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1}}}
    cfg = synthetic_engine_config(tmp, **over)
    model, _ = engine.train_at(w[w["ds"] <= T], T, cfg, tmp)
    assert sorted(k for k in model.boosters if k.startswith("p50")) == ["p50", "p50_s1", "p50_s2"]
    p = engine.save(model, tmp_path / "m")
    fc = engine.predict(p, w[w["ds"] <= T], horizon=4)
    assert len(fc) and (fc["p10"] <= fc["p50"]).all() and (fc["p50"] <= fc["p90"]).all()
    fr = engine._frame_at(w[w["ds"] <= T], T, cfg)
    engine.set_categories(fr, cfg, model.categories)
    a, b = model.boosters["p50"].predict(fr[model.features]), model.boosters["p50_s1"].predict(fr[model.features])
    assert not np.allclose(a, b)  # seeds differ once rows / features are subsampled


def test_hybrid_blends_only_steady_high_volume_series(setup):
    tmp, w = setup
    hy = {"enabled": True, "weight": 0.7, "window": 13, "demand_types": ["smooth"], "volume_bands": ["top 1%", "top 1-10%"]}
    cfg = synthetic_engine_config(tmp, hybrid=hy)
    hist = w[w["ds"] <= T]
    frame = engine._frame_at(hist, T, cfg)
    ids = engine.hybrid_ids(hist, T, frame, cfg)
    assert 0 < len(ids) < frame["unique_id"].nunique()
    out = frame[["unique_id", "target_date"]].rename(columns={"target_date": "ds"}).assign(p50=10.0, p10=5.0, p90=15.0)
    new = engine.apply_hybrid(out.copy(), hist, T, frame, cfg)
    changed = new.loc[new["p50"] != 10.0, "unique_id"].unique()
    assert set(changed) <= set(ids)
    from src.models.baselines import moving_avg
    ma = moving_avg(hist, 13, 13).set_index(["unique_id", "ds"])["forecast"]
    r = new[new["unique_id"] == ids[0]].iloc[0]
    assert r["p50"] == pytest.approx(0.7 * 10 + 0.3 * ma[(ids[0], r["ds"])])
    assert r["p90"] - r["p50"] == pytest.approx(5.0) or r["p10"] == 0
