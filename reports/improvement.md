# Stage 4: improving the engine (v1.0 → v1.1)

**Result: engine v1.1 = v1.0 + the steady-series hybrid at weight 0.7.**
- **VN1** (folds B–E): mean score 0.4958 → **0.4931**.
- **M5** (folds F1–F4): mean score 0.5230 → **0.5141**.
- **80% coverage:** 77.2% on VN1 and 80.8% on M5, both above the 75% floor.
- **Not changed:** the model and the features. Tuning found nothing better than v1.0, and the seed ensemble was
  not tested.

**v1.1 config hash** (sha256 of the resolved config, first 16 chars, paths made relative to the repo):

| | v1.1 | v1.0 |
|---|---|---|
| VN1 | `10e0cb083d8d7ea7` | `8df837e2b804ef23` |
| M5 | `9f36a57eb70271a8` | `f09b3b7d6af31f91` |

The model artifact's `meta.json` stores the hash next to `version: 1.1.0`.

**Validation data:** VN1 folds B, C, D and E (E = Phase 1) plus the M5 backtest folds F1–F4. VN1 Phase 2 and the
M5 sealed weeks were not read for any decision: both are spent.

**Keep rule:** a change is kept only if all of these hold:
- it lowers the mean VN1 score on B–E;
- it lowers the mean M5 score on F1–F4;
- each dataset's mean 80% coverage stays at or above 75%.

## 1. Diagnostic: where v1.0 loses on M5

Source: `python -m src.experiment_improve --stage diagnose`, written to `outputs/improve/diagnostic_m5.csv`. It
compares the v1.0 engine with blend_0.25 on the M5 backtest. Figures are means over F1–F4.

| segment | unit share | engine score | engine WAPE | engine bias | blend score | blend WAPE | blend bias |
|---|---|---|---|---|---|---|---|
| smooth | 77.7% | 0.450 | 0.399 | −5.1% | 0.445 | 0.421 | +1.1% |
| intermittent | 15.7% | 0.774 | 0.697 | −7.7% | 0.938 | 0.754 | −18.5% |
| erratic | 3.8% | 0.654 | 0.597 | −0.9% | 0.752 | 0.658 | +4.7% |
| lumpy | 2.3% | 0.870 | 0.775 | −1.2% | 0.960 | 0.830 | −13.1% |
| top 1% | 15.1% | 0.390 | 0.321 | −4.8% | 0.425 | 0.345 | +3.2% |
| top 1–10% | 34.7% | 0.451 | 0.405 | −4.7% | 0.461 | 0.432 | +1.2% |
| rest 90% | 50.0% | 0.611 | 0.548 | −6.3% | 0.647 | 0.580 | −6.7% |

| fold | engine score | blend score | engine bias | blend bias |
|---|---|---|---|---|
| F1 | **0.511** | 0.547 | −2.4% | −2.3% |
| F2 | 0.571 | **0.557** | −9.7% | −6.7% |
| F3 | **0.489** | 0.497 | −4.2% | −2.0% |
| F4 | 0.521 | **0.486** | −6.9% | +0.0% |

- **WAPE:** the engine is lower than the blend in every segment.
- **Bias:** its losses (F2, F4) come from under-forecasting, and most of that sits in the smooth, high-volume
  series: three-quarters of units.
- **Blend:** it is close to unbiased on those series, because a moving average tracks the recent level.
- **What this led to:** for smooth, high-volume series only, pull the engine part of the way toward
  moving_avg_13.

## 2. Candidates

| change | VN1 mean | M5 mean | VN1 cov | M5 cov | B | C | D | E | F1 | F2 | F3 | F4 | keep |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v1.0 (reference) | 0.4958 | 0.5230 | 77.3% | 80.9% | 0.4904 | 0.4478 | 0.4739 | 0.5712 | 0.5112 | 0.5712 | 0.4886 | 0.5209 | ref |
| tuning (partial, best of 14 trials) | n/a | n/a | n/a | n/a | 0.4934 | | | | | | | | stopped |
| hybrid w = 0.5 | 0.4946 | **0.5095** | 77.2% | 80.7% | 0.4950 | 0.4535 | 0.4703 | **0.5595** | 0.5105 | **0.5573** | **0.4769** | **0.4933** | passes |
| **hybrid w = 0.7 (v1.1)** | **0.4931** | 0.5141 | 77.2% | 80.8% | 0.4903 | 0.4496 | 0.4709 | 0.5617 | **0.5102** | 0.5624 | 0.4807 | 0.5030 | **kept** |

- **Tuning:** a random search over learning_rate × num_leaves × min_data_in_leaf, with early stopping on an inner
  time split (`outputs/improve/tune_trials.csv`).
  - It was stopped after 14 of 20 trials, all on the first fold (VN1 B).
  - The best trial (lr 0.03, 63 leaves, min_data_in_leaf 20) scored 0.4934 against v1.0's 0.4904. None beat
    v1.0.
  - Trials with lr 0.05 and ≥ 63 leaves were slow (up to 7 hours each) and worse. Search stopped: v1.0's
    parameters stay.
- **Seed ensemble:** not tested.
- **Hybrid:** post-processing of the saved v1.0 forecasts, so nothing was retrained. For series that are smooth
  AND in the top 10% by volume at the origin (data ≤ origin only): p50 = w × engine + (1 − w) × moving_avg_13.
  p10 and p90 shift by the same amount.
  - It changed 736–950 series per VN1 fold and 596–618 per M5 fold (out of 7,000).

## 3. Decision

- **Both weights pass the keep rule. v1.1 uses w = 0.7.**
  - Its VN1 gain is about twice that of w = 0.5 (−0.0027 vs −0.0012).
  - At w = 0.5, VN1 folds B and C get worse.
  - w = 0.5 is better on M5 (−0.0135 vs −0.0089). w = 0.7 still improves every M5 fold.
- **Where the gain comes from:** mostly bias, not accuracy. On the series the hybrid touches:
  - **M5 F4:** bias goes from −7.4% to −3.3% at w = 0.7.
  - **M5 F2:** bias goes from −10.8% to −9.0%.
  - **WAPE:** about flat on those series.
- **Overlap with a future fix:** an explicit growth or bias correction would target the same error. If one is
  added later, re-test the hybrid on top of it.
- **Check on the real engine path:** `python -m src.experiment_improve --stage run --candidate v1.1` retrains and
  forecasts all 8 folds through `engine.evaluate_fold`. The hybrid there is applied inside `engine.predict`. Every
  fold's score, WAPE, bias, coverage and width equals `outputs/improve/runs/v1.0+hybrid_w0.7/scores.csv` exactly.

## 4. Config and reproducibility

- **v1.1 defaults:** `configs/defaults.yaml` now has
  `hybrid: {enabled: true, weight: 0.7, window: 13, demand_types: [smooth], volume_bands: ["top 1%", "top 1-10%"]}`.
  `vn1.yaml` and `m5.yaml` are unchanged.
- **Restoring v1.0:** `configs/engine_v1.0.yaml` (`hybrid: {enabled: false}`). Load "VN1 + v1.0" with
  `load_config("configs/vn1.yaml", "configs/engine_v1.0.yaml")` or `get_config(ENGINE_V1_0)`.
- **Regression tests** (`tests/test_regression_vn1.py`, `pytest -m slow`):
  - Phase 1 0.5711712612959301 and Phase 2 0.48788770583004526 still reproduce. That is the frozen final-model
    path, which has no hybrid.
  - With the v1.0 config, the engine path on Phase 1 (origin 2023-10-02) gives 0.5711712612959301.
- **Quick test:** the hybrid is on in the default VN1 and M5 configs and off with `engine_v1.0.yaml`.
- **Headline scores:** the reported VN1 Phase 1 / Phase 2 scores and the M5 sealed score are v1.0 results. v1.1
  has not been scored on any held-out data, and won't be, because those sets are spent.
