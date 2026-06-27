"""
experiment_3_window.py
Experiment 3 — historical training-window variation.

Question: how much historical data should the model train on? Holds the 2024
validation year and 2025 test year FIXED, and varies how far back the training
window reaches (anchored-end design: every window ENDS at the train boundary,
week 208, and differs only in its start).

Why anchored-end (not sliding): it isolates "amount of history" as the single
variable while holding the recency of the newest training data constant, so any
performance difference is attributable to how far back the window reaches, not
to how recent its newest data is. Sliding windows are unexplored in the
reviewed literature and would require separate justification.

Hypothesis (non-monotonic, both arms sourced):
  - SHORT windows lose: too few rare-event positives to learn from
    (insufficient-history limitation, Zhang et al. 2020; plus the 2.716% rate).
  - LONG windows may lose: older years reflect a changed city, a temporal
    mismatch with the 2025 test year (changing urban dynamics, Yuan and Wylie
    2024; fire-mitigation improvement over time, Zhou et al. 2025).
  - => an interior optimum may exist.

Mechanism: each window is one full train-and-tune cycle through the shared
harness. The training region is restricted by DROPPING rows earlier than the
window start before calling run_experiment; because the harness defines train
as week_index < VAL_WEEK_START, removing the early weeks shrinks the train
region to the window while leaving validation (2024) and test (2025) untouched.
No harness fork is needed.

Usage (in the E3 notebook):
    from experiment_3_window import run_window_suite
    e3 = run_window_suite(windows=(52,78,104,156,209), fast_dev=False)
"""
from __future__ import annotations

import pandas as pd
# --- portable import bootstrap (auto-added): make panel_config importable from any launcher ---
import sys as _sys, pathlib as _pl
for _d in _pl.Path(__file__).resolve().parents:
    if (_d / 'panel_config.py').exists():
        _sys.path.insert(0, str(_d)); break
# --- end bootstrap ---

from panel_config import (
    KEY_COLS, TARGET_BINARY, TARGET_COUNT, VAL_WEEK_START, TEST_WEEK_START,
    TRAIN_WEEK_END_EXCL, N_CV_FOLDS, PANEL_DIR,
)
from harness import run_experiment, ExperimentConfig, load_matrix
import harness as _H


# ---------------------------------------------------------------------
# 1. Adaptive fold count: short windows cannot support k=5 folds.
# ---------------------------------------------------------------------
def _max_folds_for(n_weeks, desired=N_CV_FOLDS, min_block=8):
    """
    Largest fold count k (<= desired) such that each forward-chaining block has
    at least min_block weeks. Floor of 2 folds. Keeps the rare class adequately
    populated per fold in the shortest windows.
    """
    k = desired
    while k >= 2:
        block = n_weeks // (k + 1)
        if block >= min_block:
            return k
        k -= 1
    return 2


# ---------------------------------------------------------------------
# 2. The E3 driver
# ---------------------------------------------------------------------
def run_window_suite(windows=(52, 78, 104, 156, 209), feature_cols=None,
                     fast_dev=False, autosave=True, verbose=True, df=None):
    """
    windows : iterable of training-window LENGTHS in weeks (anchored to end at
              week TRAIN_WEEK_END_EXCL-1 = 208). 209 == full train region.
    Returns a dict with a tidy summary DataFrame across windows.
    """
    log = print if verbose else (lambda *a, **k: None)
    if df is None:
        df = load_matrix()
    if feature_cols is None:
        feature_cols = [c for c in df.columns
                        if c not in set(KEY_COLS + [TARGET_BINARY, TARGET_COUNT])]

    train_end = TRAIN_WEEK_END_EXCL - 1   # 208, last training week (inclusive)
    full_len = TRAIN_WEEK_END_EXCL        # 209 weeks: 0..208

    log("=" * 70)
    log("EXPERIMENT 3 — historical training-window variation (anchored-end)")
    log("=" * 70)
    log(f"validation fixed: weeks {VAL_WEEK_START}..{TEST_WEEK_START-1} (2024)")
    log(f"test fixed:       weeks {TEST_WEEK_START}.. (2025)")
    log(f"train end anchored at week {train_end}; windows vary the start")

    rows = []
    per_window = {}
    for N in windows:
        N = min(N, full_len)
        start = (train_end + 1) - N           # inclusive start week
        start = max(start, 0)
        actual_len = (train_end + 1) - start

        # restrict training history: drop rows earlier than `start` BUT keep all
        # validation/test rows (week >= VAL_WEEK_START). This shrinks only the
        # harness train region (week < VAL_WEEK_START).
        keep = (df["week_index"] >= start) | (df["week_index"] >= VAL_WEEK_START)
        df_w = df[keep].reset_index(drop=True)

        # adapt fold count to the window length, with a floor
        k = _max_folds_for(actual_len)
        _orig_k = _H.N_CV_FOLDS
        _H.N_CV_FOLDS = k   # harness reads this at fold construction

        log("\n" + "-" * 70)
        log(f"WINDOW {N}w  -> train weeks {start}..{train_end} "
            f"({actual_len} weeks), CV folds k={k}")
        train_pos = int(df_w[df_w.week_index < VAL_WEEK_START][TARGET_BINARY].sum())
        train_rows = int((df_w.week_index < VAL_WEEK_START).sum())
        log(f"  train rows={train_rows:,}  train positives={train_pos:,}")

        cfg = ExperimentConfig(
            name=f"E3_window_{N}w",
            feature_cols=feature_cols,
            fast_dev=fast_dev,
            autosave=autosave,
            verbose=verbose,
        )
        try:
            res = run_experiment(cfg, df_w)
        finally:
            _H.N_CV_FOLDS = _orig_k   # always restore

        r = res["results"]
        def g(model, col):
            s = r.loc[r["model"] == model, col]
            return float(s.iloc[0]) if len(s) else float("nan")

        rows.append({
            "window_weeks": N,
            "train_start_week": start,
            "actual_train_weeks": actual_len,
            "cv_folds": k,
            "train_positives": train_pos,
            "ensemble_test_pr_auc": g("ensemble", "test_pr_auc"),
            "ensemble_test_roc_auc": g("ensemble", "test_roc_auc"),
            "best_single_pr_auc": float(
                r.loc[~r["model"].isin(["ensemble"]), "test_pr_auc"].max()),
            "lr_baseline_pr_auc": g("lr", "test_pr_auc"),
        })
        per_window[N] = res

    summary = pd.DataFrame(rows).sort_values("window_weeks").reset_index(drop=True)

    # identify the optimum window by ensemble PR-AUC
    best_row = summary.loc[summary["ensemble_test_pr_auc"].idxmax()]
    log("\n" + "=" * 70)
    log("E3 SUMMARY (ensemble test PR-AUC by training-window length)")
    log("=" * 70)
    log(summary[["window_weeks", "actual_train_weeks", "cv_folds",
                 "train_positives", "ensemble_test_pr_auc",
                 "ensemble_test_roc_auc"]].to_string(index=False))
    log(f"\noptimal window: {int(best_row['window_weeks'])}w "
        f"(PR-AUC {best_row['ensemble_test_pr_auc']:.4f})")

    # crude shape check: is the optimum interior (non-monotonic) or at an end?
    pr = summary["ensemble_test_pr_auc"].to_numpy()
    if pr.argmax() == 0:
        shape = "monotone-decreasing (shortest best; longer history hurts)"
    elif pr.argmax() == len(pr) - 1:
        shape = "monotone-increasing (longest best; more history helps)"
    else:
        shape = "non-monotonic (interior optimum, as hypothesised)"
    log(f"curve shape: {shape}")

    out = {"summary": summary, "per_window": per_window,
           "optimal_window_weeks": int(best_row["window_weeks"]),
           "curve_shape": shape}

    if autosave:
        d = PANEL_DIR / "experiment_outputs"
        d.mkdir(parents=True, exist_ok=True)
        summary.to_csv(d / "E3_window_summary.csv", index=False)
        log(f"\n[autosave] wrote {d/'E3_window_summary.csv'}")

    return out
