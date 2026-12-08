"""LightGBM for the global direct multi-horizon model.

Objective tweedie: suits non-negative, zero-heavy demand (a point mass at 0 plus a skewed tail).
The model learns the SCALED target; predictions are multiplied back by `scale`.
"""
import lightgbm as lgb
import numpy as np
import pandas as pd

def select_features(features: list[str], use_ids: bool, id_features=()) -> list[str]:
    """All features, or all except the hierarchy ids (config dataset.hierarchy) when use_ids is false."""
    return list(features) if use_ids else [f for f in features if f not in set(id_features)]


def dataset(train: pd.DataFrame, features: list[str], weight_by_scale: bool = True, params: dict | None = None) -> lgb.Dataset:
    """Binned training set (label = scaled target, weight = scale). Build once, reuse for several fits."""
    train = train[train["target"].notna()]
    weight = train["scale"].astype(float) if weight_by_scale else None
    return lgb.Dataset(train[features], label=train["target"].astype(float), weight=weight, free_raw_data=True,
                       params=params)


def best_rounds(ds: lgb.Dataset, train_idx, valid_idx, params: dict, max_rounds: int, patience: int) -> int:
    """Early stopping on an inner time split of the training rows (weighted L1 = absolute error in units)."""
    ds.construct()
    dtr, dva = ds.subset(np.asarray(train_idx)), ds.subset(np.asarray(valid_idx))
    p = {**params, "metric": "l1"}
    b = lgb.train(p, dtr, num_boost_round=max_rounds, valid_sets=[dva],
                  callbacks=[lgb.early_stopping(patience, verbose=False)])
    return int(b.best_iteration or max_rounds)


def fit(train: pd.DataFrame, features: list[str], params: dict, weight_by_scale: bool = True,
        clip_target: float | None = None, num_boost_round: int = 100) -> lgb.Booster:
    """weight_by_scale: weight each row by its series scale, so the loss counts units the way the
    VN1 score does (a 1,000/week series matters more than a 1/week one).
    clip_target: cap the scaled target (limits rows where a near-zero scale inflates it)."""
    train = train[train["target"].notna()]
    label = train["target"].astype(float)
    if clip_target is not None:
        label = label.clip(upper=clip_target)
    weight = train["scale"].astype(float) if weight_by_scale else None
    ds = lgb.Dataset(train[features], label=label, weight=weight, free_raw_data=True)
    return lgb.train(params, ds, num_boost_round=num_boost_round)  # VN1 v1.0: 100 rounds, default rate / leaves


def predict(model: lgb.Booster, valid: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    fc = valid[["unique_id", "target_date"]].rename(columns={"target_date": "ds"}).copy()
    fc["forecast"] = np.clip(model.predict(valid[features]), 0, None) * valid["scale"].to_numpy(float)
    return fc


def importance(model: lgb.Booster, features: list[str]) -> pd.DataFrame:
    imp = pd.DataFrame({"feature": features, "gain": model.feature_importance("gain"),
                        "splits": model.feature_importance("split")}).sort_values("gain", ascending=False)
    imp["gain_share"] = imp["gain"] / imp["gain"].sum()
    return imp


def fit_predict(train, valid, features, params, weight_by_scale: bool = False, clip_target=None):
    """Fit + predict + importance in one call (used by the feature-stage smoke test)."""
    model = fit(train, features, params, weight_by_scale, clip_target)
    return model, predict(model, valid, features), importance(model, features)
