"""
experiment_2_missingness.py
Experiment 2 — inference-time missingness robustness.

Design (settled with sources):
  - Train ONCE on the full feature set via the shared harness (no retraining
    per scenario), following the robustness-evaluation convention that a model
    trained on complete data is then probed under degraded inputs at inference
    (Lipton, Kale and Wetzel, 2016; the inference-time-unavailability gap named
    by Lee et al., 2025).
  - Mechanism A (point ablation): blank an entire source for the whole test set.
  - Mechanism B (degradation curve): blank a source on a swept fraction of test
    rows (0/25/50/75/100 per cent).
  - Comparison (Arnaud et al., 2023; Lipton et al., 2016):
      * INDICATOR strategy : value -> 0 AND aux_<src>_present -> 0
                             (the model is told the source is absent)
      * DROPOUT  strategy  : value -> 0 but aux_<src>_present left ON
                             (the model is NOT told; the gap isolates the value
                              of the missingness indicator)
      * ORACLE             : nothing blanked (upper bound = E1 full_jin)

This module only TRANSFORMS the held-out test matrix and re-predicts with the
already-calibrated models. It never retrains.

Usage (in the E2 notebook):
    from harness import run_experiment, ExperimentConfig, load_matrix
    from experiment_2_missingness import run_missingness_suite, SOURCE_COLS
    base = run_experiment(ExperimentConfig("E2_train_full", feats, autosave=True), df)
    e2 = run_missingness_suite(base, df)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
# --- portable import bootstrap (auto-added): make panel_config importable from any launcher ---
import sys as _sys, pathlib as _pl
for _d in _pl.Path(__file__).resolve().parents:
    if (_d / 'panel_config.py').exists():
        _sys.path.insert(0, str(_d)); break
# --- end bootstrap ---

from panel_config import (
    TARGET_BINARY, FIRE_HISTORY_COL, PANEL_DIR, SEED,
)
from harness import bootstrap_pr_auc_diff


# ---------------------------------------------------------------------
# 1. Source -> (value columns, present-indicator column)
# ---------------------------------------------------------------------
# Defined by prefix against the real schema. The present indicator is the
# column the INDICATOR strategy flips off and the DROPOUT strategy leaves on.
def build_source_map(feature_cols):
    """
    Returns {source: {"value_cols": [...], "present_col": str|None}}.
    Value cols are all of the source's columns EXCEPT its present indicator.
    Population and fire-history have no present indicator (single dense col).
    """
    prefixes = {
        "dld":         "aux_dld",
        "rent":        "aux_rent",
        "traffic":     "aux_traffic",
        "weather":     "aux_wx_",
        "poi":         "aux_poi",
        "population":  "aux_population",
        "fire_history": FIRE_HISTORY_COL,
    }
    present_by_source = {
        "dld": "aux_dld_present",
        "rent": "aux_rent_present",
        "traffic": "aux_traffic_present",
    }
    src_map = {}
    for src, pre in prefixes.items():
        cols = [c for c in feature_cols if c.startswith(pre)]
        if not cols:
            continue
        present = present_by_source.get(src)
        if present and present in cols:
            value_cols = [c for c in cols if c != present]
        else:
            present = None
            value_cols = cols
        src_map[src] = {"value_cols": value_cols, "present_col": present}
    return src_map


# ---------------------------------------------------------------------
# 2. Missingness transforms on the test design matrix
# ---------------------------------------------------------------------
def _apply_missingness(X, feat_index, src_info, strategy, row_mask):
    """
    Return a COPY of X with one source blanked on the rows in row_mask.
      strategy == "indicator": value cols -> 0, present col -> 0
      strategy == "dropout"  : value cols -> 0, present col left UNCHANGED
    feat_index maps column name -> position in X.
    """
    Xm = X.copy()
    for c in src_info["value_cols"]:
        Xm[np.ix_(row_mask, [feat_index[c]])] = 0.0
    if strategy == "indicator" and src_info["present_col"] is not None:
        Xm[np.ix_(row_mask, [feat_index[src_info["present_col"]]])] = 0.0
    # dropout: leave present col as-is (the model is not told)
    return Xm


# ---------------------------------------------------------------------
# 3. Predict with the trained ensemble (+ members) on a transformed matrix
# ---------------------------------------------------------------------
def _predict_all(base_result, X):
    """
    Re-predict calibrated probabilities for every model and the PR-AUC-weighted
    tree ensemble on a (possibly transformed) test matrix X.
    """
    cal = base_result["_calibrated"]
    preds = {}
    for name, model in cal.items():
        preds[name] = model.predict_proba(X)[:, 1]
    ens = np.zeros(X.shape[0], dtype=float)
    for m, w in base_result["_ensemble_weights_ordered"]:
        ens += w * preds[m]
    preds["ensemble"] = ens
    return preds


def _score(y, p):
    return {"pr_auc": float(average_precision_score(y, p)),
            "roc_auc": float(roc_auc_score(y, p))}


# ---------------------------------------------------------------------
# 4. The E2 driver
# ---------------------------------------------------------------------
def run_missingness_suite(base_result, df=None, rates=(0.0, 0.25, 0.50, 0.75, 1.0),
                          focus_model="ensemble", autosave=True, verbose=True):
    """
    base_result : the dict returned by harness.run_experiment on the FULL set.
    Returns a dict of tidy DataFrames: 'ablation' (mechanism A) and 'curve'
    (mechanism B), plus the oracle reference row.
    """
    log = print if verbose else (lambda *a, **k: None)
    feats = base_result["_feature_cols"]
    feat_index = {c: i for i, c in enumerate(feats)}
    df_te = base_result["_df_test"]
    X_te = df_te[feats].to_numpy()
    y_te = df_te[TARGET_BINARY].to_numpy()

    src_map = build_source_map(feats)
    log("=" * 70)
    log("EXPERIMENT 2 — inference-time missingness")
    log("=" * 70)
    log(f"test rows={len(y_te):,}  positives={int(y_te.sum()):,}")
    log(f"sources probed: {list(src_map.keys())}")
    for s, info in src_map.items():
        tag = info["present_col"] or "(no indicator)"
        log(f"  {s:<13}: {len(info['value_cols'])} value cols, indicator={tag}")

    # ---- ORACLE (nothing missing) ----
    oracle_pred = _predict_all(base_result, X_te)
    oracle = _score(y_te, oracle_pred[focus_model])
    log(f"\nORACLE ({focus_model}): PR-AUC={oracle['pr_auc']:.4f}  "
        f"ROC-AUC={oracle['roc_auc']:.4f}")

    rng = np.random.default_rng(SEED)
    all_rows_mask = np.ones(len(y_te), dtype=bool)

    # ---- MECHANISM A: full-source ablation, indicator vs dropout ----
    log("\n" + "-" * 70)
    log("MECHANISM A — full-source ablation (whole test set)")
    log("-" * 70)
    ablation = []
    for src, info in src_map.items():
        for strat in ("indicator", "dropout"):
            # dropout only meaningful if the source HAS an indicator to leave on;
            # for sources without one, indicator==dropout, record once as 'no_indicator'.
            if strat == "dropout" and info["present_col"] is None:
                continue
            Xm = _apply_missingness(X_te, feat_index, info, strat, all_rows_mask)
            preds = _predict_all(base_result, Xm)
            sc = _score(y_te, preds[focus_model])
            drop = oracle["pr_auc"] - sc["pr_auc"]
            ablation.append({
                "source": src, "strategy": strat,
                "has_indicator": info["present_col"] is not None,
                "pr_auc": sc["pr_auc"], "roc_auc": sc["roc_auc"],
                "pr_auc_drop_vs_oracle": drop,
                "pct_pr_auc_retained": 100 * sc["pr_auc"] / oracle["pr_auc"],
            })
            log(f"  {src:<13} {strat:<10} PR-AUC={sc['pr_auc']:.4f} "
                f"(drop {drop:+.4f}, retains {100*sc['pr_auc']/oracle['pr_auc']:.1f}%)")

    ablation_df = pd.DataFrame(ablation)

    # indicator-vs-dropout gap per source (the Lipton 2016 effect)
    log("\nINDICATOR vs DROPOUT gap (PR-AUC, indicator - dropout):")
    gap_rows = []
    for src, info in src_map.items():
        if info["present_col"] is None:
            continue
        ind = ablation_df[(ablation_df.source == src) & (ablation_df.strategy == "indicator")]["pr_auc"].iloc[0]
        dro = ablation_df[(ablation_df.source == src) & (ablation_df.strategy == "dropout")]["pr_auc"].iloc[0]
        # bootstrap CI on the indicator-minus-dropout difference at full ablation
        Xi = _apply_missingness(X_te, feat_index, info, "indicator", all_rows_mask)
        Xd = _apply_missingness(X_te, feat_index, info, "dropout", all_rows_mask)
        pi = _predict_all(base_result, Xi)[focus_model]
        pdd = _predict_all(base_result, Xd)[focus_model]
        b = bootstrap_pr_auc_diff(y_te, pi, pdd)
        star = " *" if b["excludes_zero"] else ""
        gap_rows.append({"source": src, "indicator_pr_auc": ind, "dropout_pr_auc": dro,
                         "gap": ind - dro, "ci_low": b["ci_low"], "ci_high": b["ci_high"],
                         "excludes_zero": b["excludes_zero"]})
        log(f"  {src:<13} indicator={ind:.4f} dropout={dro:.4f} "
            f"gap={ind-dro:+.4f} [{b['ci_low']:+.4f}, {b['ci_high']:+.4f}]{star}")
    gap_df = pd.DataFrame(gap_rows)

    # ---- MECHANISM B: degradation curve (indicator strategy) ----
    # Use NESTED masks: a single random permutation of test rows; rate r blanks
    # the first r-fraction of that permutation. So rows missing at 25 per cent
    # remain missing at 50/75/100, giving a clean monotone degradation curve
    # rather than independent draws per rate.
    log("\n" + "-" * 70)
    log("MECHANISM B — degradation curve (indicator strategy, swept rate, nested)")
    log("-" * 70)
    perm = rng.permutation(len(y_te))
    curve = []
    for src, info in src_map.items():
        for rate in rates:
            if rate == 0.0:
                sc = oracle
            else:
                n_miss = int(round(rate * len(y_te)))
                row_mask = np.zeros(len(y_te), dtype=bool)
                row_mask[perm[:n_miss]] = True
                Xm = _apply_missingness(X_te, feat_index, info, "indicator", row_mask)
                sc = _score(y_te, _predict_all(base_result, Xm)[focus_model])
            curve.append({"source": src, "rate": rate,
                          "pr_auc": sc["pr_auc"], "roc_auc": sc["roc_auc"],
                          "pct_retained": 100 * sc["pr_auc"] / oracle["pr_auc"]})
        row = curve[-len(rates):]
        log(f"  {src:<13} " + "  ".join(f"{r['rate']:.2f}:{r['pr_auc']:.4f}" for r in row))
    curve_df = pd.DataFrame(curve)

    out = {
        "oracle": oracle,
        "focus_model": focus_model,
        "ablation": ablation_df,
        "indicator_vs_dropout": gap_df,
        "curve": curve_df,
        "source_map": {s: {"n_value_cols": len(i["value_cols"]),
                           "present_col": i["present_col"]} for s, i in src_map.items()},
    }

    if autosave:
        d = PANEL_DIR / "experiment_outputs"
        d.mkdir(parents=True, exist_ok=True)
        ablation_df.to_csv(d / "E2_ablation.csv", index=False)
        gap_df.to_csv(d / "E2_indicator_vs_dropout.csv", index=False)
        curve_df.to_csv(d / "E2_degradation_curve.csv", index=False)
        pd.DataFrame([{"focus_model": focus_model, **oracle}]).to_csv(
            d / "E2_oracle.csv", index=False)
        log(f"\n[autosave] wrote E2_ablation.csv, E2_indicator_vs_dropout.csv, "
            f"E2_degradation_curve.csv, E2_oracle.csv to {d}")

    return out
