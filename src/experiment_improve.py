"""Stage 4, improvement:   python -m src.experiment_improve --stage <stage>

Validation = VN1 folds B, C, D, E (E = Phase 1) + M5 backtest folds F1-F4. VN1 Phase 2 and the M5
sealed weeks are never read here.

diagnose  M5 backtest: engine vs blend_0.25 per fold x volume band x demand type
run       --candidate NAME: the real engine path (engine.evaluate_fold, conformal intervals) on all 8 folds
tune      random search (<= 20 trials) over learning_rate x num_leaves x min_data_in_leaf, rounds by early
          stopping on an inner time split of each fold's training rows; one dataset per fold, reused by trials
hybrid    steady-series hybrid (smooth + top 10% volume at the origin) on top of a candidate's saved forecasts

Candidates: v1.0 = configs/engine_v1.0.yaml overrides (no hybrid); v1.1 = the defaults (hybrid w = 0.7, kept).

Keep rule: a change is kept only if it lowers the mean VN1 score on B-E AND the mean on F1-F4, and the mean
80% coverage of each dataset stays >= 75%.
"""
import argparse
import copy
import gc
import itertools
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from src import engine
from src.backtest import training_origins
from src.config import ENGINE_V1_0, PROJECT_ROOT, _read, get_config, load_config
from src.evaluation import complete_with_zeros, load_phase0
from src.final_model import segments_at_origin
from src.metrics import point_metrics
from src.models import lgbm
from src.models.postprocess import cap_forecasts

OUT = PROJECT_ROOT / "outputs" / "improve"
WEEK = pd.Timedelta(weeks=1)
VN1_FOLDS, M5_FOLDS = ["B", "C", "D", "E"], ["F1", "F2", "F3", "F4"]
GRID = {"learning_rate": [0.03, 0.05, 0.1], "num_leaves": [31, 63, 127], "min_data_in_leaf": [20, 100, 500]}
N_TRIALS, TRIAL_SEED = 20, 0
EARLY_STOPPING = {"enabled": True, "valid_weeks": 13, "max_rounds": 3000, "patience": 50}
MIN_COVERAGE = 0.75


# ----------------------------------------------------------------------------- data
def datasets() -> dict:
    """{name: (cfg, weekly, {fold: (origin, actual)})}; actuals of B-D / F1-F4 from the training data, E from Phase 1."""
    out = {}
    vcfg = get_config()
    proc = vcfg["paths"]["processed_dir"]
    vw = engine.prepare(load_phase0(proc).rename(columns={"price_raw": "price"}), vcfg)
    p1 = pd.read_parquet(proc / "phase1_actuals.parquet")[["unique_id", "ds", "y"]]
    vf = {k: pd.Timestamp(vcfg["backtest"]["folds"][k]) for k in ("B", "C", "D")}
    vf["E"] = pd.Timestamp(vcfg["splits"]["phase1_forecast_origin"])
    out["VN1"] = (vcfg, vw, {f: (T, p1 if f == "E" else _after(vw, T)) for f, T in vf.items()})
    mcfg = load_config(PROJECT_ROOT / "configs" / "m5.yaml")
    mw = engine.prepare(pd.read_parquet(mcfg["paths"]["processed_dir"] / "model_input.parquet"), mcfg)
    folds = json.loads((mcfg["paths"]["outputs_dir"] / "backtest" / "folds.json").read_text())["folds"]
    out["M5"] = (mcfg, mw, {f: (pd.Timestamp(v["origin"]), _after(mw, pd.Timestamp(v["origin"]))) for f, v in folds.items()})
    return out


def _after(w, T):
    return w[(w["ds"] > T) & (w["ds"] <= T + 13 * WEEK)][["unique_id", "ds", "y"]].reset_index(drop=True)


def merge(cfg: dict, overrides: dict) -> dict:
    c = copy.deepcopy(cfg)
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(c.get(k), dict):
            c[k] = merge(c[k], v)
        else:
            c[k] = copy.deepcopy(v)
    return c


# ----------------------------------------------------------------------------- candidates (overrides on top of each config)
def candidates() -> dict:
    v10 = _read(ENGINE_V1_0)
    c = {"v1.0": v10}
    best = OUT / "tune_best.json"
    if best.exists():
        t = json.loads(best.read_text())
        c["tuned"] = merge(v10, {"lgbm": {"params": t["params"], "early_stopping": EARLY_STOPPING}})
        c["tuned_seeds5"] = merge(c["tuned"], {"lgbm": {"seeds": [0, 1, 2, 3, 4],
                                                        "params": {"feature_fraction": 0.8, "bagging_fraction": 0.8,
                                                                   "bagging_freq": 1}}})
    for name in list(c):
        for w in (0.5, 0.7):
            c[f"{name}+hybrid_w{w}"] = merge(c[name], {"hybrid": {"enabled": True, "weight": w, "window": 13,
                                                                   "demand_types": ["smooth"],
                                                                   "volume_bands": ["top 1%", "top 1-10%"]}})
    c["v1.1"] = {}  # the defaults: v1.0 + hybrid w = 0.7, run through the real engine path
    return c


def full_params(cfg, overrides) -> dict:
    return merge(cfg, overrides)


# ----------------------------------------------------------------------------- diagnose
def stage_diagnose() -> pd.DataFrame:
    cfg, w, folds = datasets()["M5"]
    rows = []
    for f, (T, act) in folds.items():
        cache = engine._cache(w, [T], cfg, cfg["paths"]["processed_dir"])
        seg = segments_at_origin(w, T, cache, act["unique_id"].unique())
        total = act["y"].sum()
        for m in ["engine", "blend_0.25"]:
            fc = pd.read_parquet(cfg["paths"]["outputs_dir"] / "backtest" / f"{m}__{f}.parquet")
            for dim in ["all", "volume_band", "demand_type"]:
                for g in (["all"] if dim == "all" else sorted(seg[dim].unique())):
                    ids = act["unique_id"].unique() if dim == "all" else seg.index[seg[dim] == g]
                    a = act[act["unique_id"].isin(ids)]
                    if a["y"].sum() <= 0:
                        continue
                    e = a.merge(fc, on=["unique_id", "ds"])
                    rows.append({"fold": f, "method": m, "dim": dim, "group": g, "series": len(ids),
                                 "unit_share": a["y"].sum() / total, **point_metrics(fc[fc["unique_id"].isin(ids)], a),
                                 "abs_err_of_total": (e["forecast"] - e["y"]).abs().sum() / total,
                                 "signed_err_of_total": (e["forecast"] - e["y"]).sum() / total})
    r = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    r.to_csv(OUT / "diagnostic_m5.csv", index=False)
    return r


# ----------------------------------------------------------------------------- run (real engine path)
def score_fold(fc, act, iv=None) -> dict:
    r = point_metrics(fc, act)
    if iv is not None:
        r.update({k: v for k, v in engine.interval_stats(iv, act).items() if k in ("coverage", "relative_width")})
    return r


def stage_run(name: str, data=None) -> pd.DataFrame:
    ov = candidates()[name]
    if "+hybrid_w" in name:
        raise SystemExit("hybrid candidates are evaluated with --stage hybrid (post-processing of saved forecasts)")
    data = data or datasets()
    d = OUT / "runs" / name
    d.mkdir(parents=True, exist_ok=True)
    rows = []
    for ds, (cfg0, w, folds) in data.items():
        cfg = full_params(cfg0, ov)
        for f, (T, act) in folds.items():
            path = d / f"{f}.parquet"
            if not path.exists():
                t0 = time.time()
                r = engine.evaluate_fold(w, T, cfg, actual=act, work_dir=cfg["paths"]["processed_dir"], baseline=False)
                r["methods"][cfg["intervals"]["method"]]["forecast"].to_parquet(path, index=False)
                (d / f"{f}.json").write_text(json.dumps({"seconds": round(time.time() - t0), **{
                    k: r["model_meta"].get(k) for k in ("train_rows", "n_train_origins", "version", "config_hash")}}))
                del r
                gc.collect()
            iv = pd.read_parquet(path)
            res = score_fold(iv.rename(columns={"p50": "forecast"}), act, iv)
            rows.append({"candidate": name, "dataset": ds, "fold": f, **res})
            print(f"{name} {ds} {f}: score {res['score']:.4f} coverage {res['coverage']:.3f}", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(d / "scores.csv", index=False)
    return out


# ----------------------------------------------------------------------------- tune (fast path, same pieces)
def trials() -> list[dict]:
    combos = list(itertools.product(*GRID.values()))
    pick = np.random.default_rng(TRIAL_SEED).choice(len(combos), size=min(N_TRIALS, len(combos)), replace=False)
    return [dict(zip(GRID, combos[i])) for i in sorted(pick)]


def trial_id(p: dict) -> str:
    return f"lr{p['learning_rate']}_nl{p['num_leaves']}_md{p['min_data_in_leaf']}"


def stage_tune(data=None) -> pd.DataFrame:
    """For each fold: one training set, one LightGBM dataset; every trial = early stopping on the inner split,
    refit on all training rows with that many rounds, forecast at the origin, cap, score. Resumable."""
    OUT.mkdir(parents=True, exist_ok=True)
    log = OUT / "tune_trials.csv"
    done = pd.read_csv(log) if log.exists() else pd.DataFrame(columns=["fold", "trial"])
    data = data or datasets()
    tr = trials()
    for ds, (cfg0, w, folds) in data.items():
        for f, (T, act) in folds.items():
            todo = [p for p in tr if not ((done["fold"] == f) & (done["trial"] == trial_id(p))).any()]
            if not todo:
                continue
            cfg = merge(cfg0, {"lgbm": {"early_stopping": EARLY_STOPPING}})
            t0 = time.time()
            origins = training_origins(engine._training_start(cfg, w), T, cfg)
            cache = engine._cache(w, set(origins) | {T}, cfg, cfg["paths"]["processed_dir"])
            hist = w[w["ds"] <= T]
            train, feats, cats = engine._training_frame(cache, origins, T, cfg, hist)
            fit_idx, valid_idx = engine.early_stopping_split(train["origin"], T, cfg)
            dset = lgbm.dataset(train, feats, cfg["lgbm"]["weight_by_scale"], {"feature_pre_filter": False})
            dset.construct()
            n_rows = len(train)
            del train
            gc.collect()
            frame = engine._frame_at(hist, T, cfg, cache)
            engine.set_categories(frame, cfg, cats)
            print(f"tune {ds} {f}: {n_rows:,} rows, data ready in {time.time() - t0:.0f} s", flush=True)
            for p in todo:
                t1 = time.time()
                params = {**cfg["lgbm"]["params"], **p}
                rounds = lgbm.best_rounds(dset, fit_idx, valid_idx, params, EARLY_STOPPING["max_rounds"],
                                          EARLY_STOPPING["patience"])
                b = lgb.train(params, dset, num_boost_round=rounds)
                fc = frame[["unique_id", "target_date"]].rename(columns={"target_date": "ds"}).copy()
                fc["forecast"] = engine.point_raw({"p50": b}, frame[feats]) * frame["scale"].to_numpy(float) \
                    * cfg["lgbm"]["bias_multiplier"]
                fc = complete_with_zeros(fc, act)
                if cfg["lgbm"].get("forecast_cap_k"):
                    fc = cap_forecasts(fc, hist, T, cfg["lgbm"]["forecast_cap_k"])[0]
                res = point_metrics(fc, act)
                row = {"dataset": ds, "fold": f, "trial": trial_id(p), **p, "rounds": rounds,
                       "seconds": round(time.time() - t1), **res}
                pd.DataFrame([row]).to_csv(log, mode="a", header=not log.exists(), index=False)
                print(f"  {trial_id(p)}: rounds {rounds}, score {res['score']:.4f} ({row['seconds']} s)", flush=True)
                del b
            del dset, frame
            gc.collect()
    res = pd.read_csv(log)
    summary = res.groupby("trial").agg(n_folds=("fold", "size"), mean_all=("score", "mean"),
                                       learning_rate=("learning_rate", "first"), num_leaves=("num_leaves", "first"),
                                       min_data_in_leaf=("min_data_in_leaf", "first"),
                                       mean_rounds=("rounds", "mean")).reset_index()
    summary = summary[summary["n_folds"] == 8].sort_values("mean_all")
    best = summary.iloc[0]
    params = {"learning_rate": float(best["learning_rate"]), "num_leaves": int(best["num_leaves"]),
              "min_data_in_leaf": int(best["min_data_in_leaf"]), "feature_pre_filter": False}
    (OUT / "tune_best.json").write_text(json.dumps({"trial": best["trial"], "params": params,
                                                    "mean_all_folds": float(best["mean_all"])}, indent=2))
    summary.to_csv(OUT / "tune_summary.csv", index=False)
    print(summary.to_string(index=False))
    return summary


# ----------------------------------------------------------------------------- hybrid (post-processing, same function as the engine)
def stage_hybrid(base: str, data=None) -> pd.DataFrame:
    data = data or datasets()
    rows = []
    for w_ in (0.5, 0.7):
        name = f"{base}+hybrid_w{w_}"
        ov = candidates()[name]
        d = OUT / "runs" / name
        d.mkdir(parents=True, exist_ok=True)
        for ds, (cfg0, w, folds) in data.items():
            cfg = full_params(cfg0, ov)
            for f, (T, act) in folds.items():
                iv = pd.read_parquet(OUT / "runs" / base / f"{f}.parquet")
                hist = w[w["ds"] <= T]
                cache = engine._cache(w, [T], cfg, cfg["paths"]["processed_dir"])
                frame = engine.load_origins(cache, [T], ["unique_id", "demand_type"])
                out = engine.apply_hybrid(iv.copy(), hist, T, frame, cfg)
                out["p10"] = np.minimum(out["p10"], out["p50"])
                out["p90"] = np.maximum(out["p90"], out["p50"])
                out.to_parquet(d / f"{f}.parquet", index=False)
                res = score_fold(out.rename(columns={"p50": "forecast"}), act, out)
                n = len(engine.hybrid_ids(hist, T, frame, cfg))
                rows.append({"candidate": name, "dataset": ds, "fold": f, "hybrid_series": n, **res})
                print(f"{name} {ds} {f}: score {res['score']:.4f} coverage {res['coverage']:.3f} ({n} series)", flush=True)
        pd.DataFrame([r for r in rows if r["candidate"] == name]).to_csv(d / "scores.csv", index=False)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- decision + report
def summarise(names: list[str]) -> pd.DataFrame:
    rows = []
    for n in names:
        p = OUT / "runs" / n / "scores.csv"
        if not p.exists():
            continue
        s = pd.read_csv(p)
        r = {"candidate": n}
        for ds in ("VN1", "M5"):
            x = s[s["dataset"] == ds]
            r[f"{ds} mean"] = x["score"].mean()
            r[f"{ds} coverage"] = x["coverage"].mean()
            for _, y in x.iterrows():
                r[y["fold"]] = y["score"]
        rows.append(r)
    return pd.DataFrame(rows)


def keep(row, ref) -> bool:
    return bool(row["VN1 mean"] < ref["VN1 mean"] and row["M5 mean"] < ref["M5 mean"]
                and row["VN1 coverage"] >= MIN_COVERAGE and row["M5 coverage"] >= MIN_COVERAGE)


config_hash = engine.config_hash  # sha256 of the resolved config, first 16 chars (path-independent)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=["diagnose", "run", "tune", "hybrid"])
    ap.add_argument("--candidate", default="v1.0")
    a = ap.parse_args(argv)
    if a.stage == "diagnose":
        r = stage_diagnose()
        print(r[r["dim"] == "all"].to_string(index=False))
    elif a.stage == "run":
        print(stage_run(a.candidate).to_string(index=False))
    elif a.stage == "tune":
        stage_tune()
    elif a.stage == "hybrid":
        print(stage_hybrid(a.candidate).to_string(index=False))


if __name__ == "__main__":
    main()
