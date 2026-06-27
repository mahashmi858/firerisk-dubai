"""
predict_next_week.py
Operational demonstrator for the SCBUFRA-Dubai fire-risk model.

PURPOSE
-------
Shows how the trained model becomes an operational weekly risk-ranking tool.
This is a proof-of-concept for the deployment discussion (Chapter 5), NOT a
production system. It demonstrates the end-to-end path:

    assemble features for the upcoming week (same lag rules)
        -> load the frozen, calibrated model
        -> predict a calibrated risk probability for each of the 219 areas
        -> rank areas, flag those above an operating threshold
        -> emit a ranked alert table (+ optional risk map)

DESIGN NOTES (grounded in the experiments)
------------------------------------------
- The model is FROZEN once and loaded for each prediction; it is not retrained
  per week. Experiment 3 found recency outweighs deep history, so the operating
  policy is to RE-FREEZE periodically on a rolling recent window (e.g. retrain
  on the most recent ~52-104 weeks every quarter), not to freeze forever.
- The operating threshold defaults to the max-F1 threshold identified in the
  Experiment 1 threshold analysis. Alternatively, flag the top-K areas to match
  inspection capacity ("we can act on 15 areas/week").
- Experiment 2 showed graceful degradation, so if a source feed is unavailable
  when assembling the upcoming week, the model still produces a usable ranking
  (with the documented retention cost), provided absence is encoded as the
  structural-absence convention: value 0 with the present-indicator off.
- Weather is the one feature that cannot be observed for a FUTURE week; in
  deployment a weather FORECAST feed is substituted. E2 showed weather absence
  costs only ~9% PR-AUC, so even a degraded/forecast weather input is tolerable.

USAGE
-----
Step 1 (once, after the experiments): freeze a production model.
    python predict_next_week.py --freeze
  This refits the four-tree ensemble + LR on the most recent FREEZE_WINDOW
  weeks (recency policy from E3), calibrates on the held validation slice, and
  saves everything needed to predict, to PROD_MODEL_PATH.

Step 2 (each operating cycle): predict for an upcoming week.
    python predict_next_week.py --predict --week 313
  or from a notebook:
    from predict_next_week import load_production_model, predict_week, alert_table
    prod = load_production_model()
    out  = predict_week(prod, feature_frame)        # feature_frame: 219 rows
    flagged = alert_table(out, threshold=prod["operating_threshold"])
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
# --- portable import bootstrap (auto-added): make panel_config importable from any launcher ---
import sys as _sys, pathlib as _pl
for _d in _pl.Path(__file__).resolve().parents:
    if (_d / 'panel_config.py').exists():
        _sys.path.insert(0, str(_d)); break
# --- end bootstrap ---

from panel_config import (
    PANEL_DIR, KEY_COLS, TARGET_BINARY, TARGET_COUNT,
    VAL_WEEK_START, TEST_WEEK_START,
    ENSEMBLE_MODELS,
)

# Reuse the experiment harness so the production model is built identically.
from harness import (
    load_matrix, fit_model, select_hyperparams, forward_chaining_folds,
    _calibrate_prefit,
)
import harness as _H
from sklearn.metrics import average_precision_score, precision_recall_curve

PROD_DIR = PANEL_DIR / "production"
PROD_DIR.mkdir(parents=True, exist_ok=True)
PROD_MODEL_PATH = PROD_DIR / "production_model.pkl"

# Recency policy from Experiment 3: refit on a recent window, not all history.
# 104 weeks (~2y) balances recency against rare-class volume; adjust per the
# E3 curve on the live data. Set to None to use the full training region.
FREEZE_WINDOW = 104


# =====================================================================
# STEP 1 — freeze a production model
# =====================================================================
def freeze_production_model(freeze_window=FREEZE_WINDOW, out_path=PROD_MODEL_PATH,
                            verbose=True):
    """
    Refit the full model stack on the most recent `freeze_window` training
    weeks, calibrate on the validation slice, compute the PR-AUC ensemble
    weights and the max-F1 operating threshold, and persist everything needed
    for prediction. Returns the saved dict.
    """
    log = print if verbose else (lambda *a, **k: None)
    df = load_matrix()
    feats = [c for c in df.columns if c not in set(KEY_COLS + [TARGET_BINARY, TARGET_COUNT])]

    # restrict to the recent window (anchored to the train boundary), per E3.
    train_end = VAL_WEEK_START - 1
    if freeze_window is not None:
        start = max(train_end + 1 - freeze_window, 0)
    else:
        start = 0
    m_train = (df["week_index"] >= start) & (df["week_index"] < VAL_WEEK_START)
    m_val = (df["week_index"] >= VAL_WEEK_START) & (df["week_index"] < TEST_WEEK_START)
    df_tr, df_va = df[m_train], df[m_val]
    log(f"freezing on train weeks {df_tr.week_index.min()}..{df_tr.week_index.max()} "
        f"({m_train.sum():,} rows, {int(df_tr[TARGET_BINARY].sum()):,} positives)")

    X_tr = df_tr[feats].to_numpy(); y_tr = df_tr[TARGET_BINARY].to_numpy()
    X_va = df_va[feats].to_numpy(); y_va = df_va[TARGET_BINARY].to_numpy()

    folds = forward_chaining_folds(df_tr["week_index"].to_numpy(), k=_H.N_CV_FOLDS)

    calibrated, val_pr_auc = {}, {}
    for kind in ["lr"] + list(ENSEMBLE_MODELS):
        best = select_hyperparams(kind, df_tr, feats, folds,
                                  fast_dev=False, cap=2, verbose=verbose)
        base = fit_model(kind, best["params"], X_tr, y_tr)
        cal = _calibrate_prefit(base, X_va, y_va, method="isotonic")
        calibrated[kind] = cal
        val_pr_auc[kind] = float(average_precision_score(y_va, cal.predict_proba(X_va)[:, 1]))
        log(f"  {kind}: val PR-AUC {val_pr_auc[kind]:.4f}")

    tree_members = [m for m in ENSEMBLE_MODELS if m in calibrated]
    w = np.array([val_pr_auc[m] for m in tree_members]); w = w / w.sum()
    weights = list(zip(tree_members, w.tolist()))

    # ensemble probabilities on validation -> max-F1 operating threshold
    ens_va = np.zeros(len(y_va))
    for m, wt in weights:
        ens_va += wt * calibrated[m].predict_proba(X_va)[:, 1]
    prec, rec, thr = precision_recall_curve(y_va, ens_va)
    f1 = 2 * prec * rec / (prec + rec + 1e-12)
    best_thr = float(thr[np.nanargmax(f1[:-1])]) if len(thr) else 0.5

    prod = {
        "feature_cols": feats,
        "calibrated": calibrated,
        "ensemble_weights": weights,
        "operating_threshold": best_thr,
        "freeze_window": freeze_window,
        "trained_on_weeks": (int(df_tr.week_index.min()), int(df_tr.week_index.max())),
        "val_pr_auc": val_pr_auc,
    }
    with open(out_path, "wb") as f:
        pickle.dump(prod, f)
    log(f"\nsaved production model -> {out_path}")
    log(f"  operating threshold (max-F1): {best_thr:.4f}")
    log(f"  ensemble weights: {[(m, round(wt,3)) for m, wt in weights]}")
    return prod


def load_production_model(path=PROD_MODEL_PATH):
    if not Path(path).exists():
        raise FileNotFoundError(
            f"No production model at {path}. Run freeze_production_model() first "
            f"(or: python predict_next_week.py --freeze).")
    with open(path, "rb") as f:
        return pickle.load(f)


# =====================================================================
# STEP 2 — predict for an upcoming week
# =====================================================================
def predict_week(prod, feature_frame):
    """
    feature_frame : DataFrame with one row per analysis area for the target
                    week. MUST contain 'analysis_area_code' and every column in
                    prod['feature_cols'] (assembled with the SAME lag rules as
                    training; weather from a forecast feed; absent sources
                    encoded as value 0 + present-indicator off).
    Returns a DataFrame: analysis_area_code, risk (calibrated ensemble prob),
    plus per-model columns, sorted by risk descending.
    """
    feats = prod["feature_cols"]
    missing = [c for c in feats if c not in feature_frame.columns]
    if missing:
        raise ValueError(f"feature_frame is missing {len(missing)} columns, e.g. {missing[:5]}")
    if "analysis_area_code" not in feature_frame.columns:
        raise ValueError("feature_frame must include 'analysis_area_code'")

    X = feature_frame[feats].to_numpy()
    out = pd.DataFrame({"analysis_area_code": feature_frame["analysis_area_code"].values})
    for name, model in prod["calibrated"].items():
        out[f"p_{name}"] = model.predict_proba(X)[:, 1]
    risk = np.zeros(len(out))
    for m, wt in prod["ensemble_weights"]:
        risk += wt * out[f"p_{m}"].to_numpy()
    out["risk"] = risk
    out = out.sort_values("risk", ascending=False).reset_index(drop=True)
    out["rank"] = np.arange(1, len(out) + 1)
    return out


def alert_table(pred, threshold=None, top_k=None):
    """
    Produce the operational alert: areas to flag this cycle.
      threshold : flag areas with risk >= threshold (default uses the model's
                  max-F1 operating threshold if available on the prediction).
      top_k     : alternatively, flag the K highest-risk areas (capacity-based).
    Pass one or the other; top_k takes precedence if both given.
    """
    if top_k is not None:
        flagged = pred.head(top_k).copy()
        rule = f"top {top_k} by risk"
    else:
        if threshold is None:
            raise ValueError("provide threshold= or top_k=")
        flagged = pred[pred["risk"] >= threshold].copy()
        rule = f"risk >= {threshold:.4f}"
    flagged = flagged[["rank", "analysis_area_code", "risk"]].reset_index(drop=True)
    print(f"ALERT: {len(flagged)} area(s) flagged ({rule})")
    return flagged


# =====================================================================
# Convenience: build a feature frame for a target week from the matrix
# (demonstrator only — in production this comes from the live feature
#  assembly pipeline, not the historical matrix).
# =====================================================================
def feature_frame_from_matrix(week_index, path=None):
    """
    DEMO helper: pull the 219 area rows for an existing week out of the
    modelling matrix, to exercise predict_week without a live feature feed.
    In production, replace this with the real upcoming-week feature assembly.
    """
    df = load_matrix() if path is None else pd.read_parquet(path)
    fr = df[df["week_index"] == week_index].copy()
    if len(fr) == 0:
        raise ValueError(f"no rows for week_index {week_index} in the matrix")
    return fr


# =====================================================================
# CLI
# =====================================================================
def _main():
    ap = argparse.ArgumentParser(description="SCBUFRA-Dubai operational demonstrator")
    ap.add_argument("--freeze", action="store_true", help="freeze a production model")
    ap.add_argument("--predict", action="store_true", help="predict for a week")
    ap.add_argument("--week", type=int, default=None, help="target week_index (demo: pulled from matrix)")
    ap.add_argument("--threshold", type=float, default=None, help="alert threshold (default: model max-F1)")
    ap.add_argument("--top-k", type=int, default=None, help="flag top-K areas instead of a threshold")
    ap.add_argument("--freeze-window", type=int, default=FREEZE_WINDOW, help="recent weeks to refit on")
    args = ap.parse_args()

    if args.freeze:
        freeze_production_model(freeze_window=args.freeze_window)

    if args.predict:
        prod = load_production_model()
        if args.week is None:
            raise SystemExit("--predict requires --week (demo pulls that week from the matrix)")
        fr = feature_frame_from_matrix(args.week)
        pred = predict_week(prod, fr)
        thr = args.threshold if args.threshold is not None else prod["operating_threshold"]
        flagged = alert_table(pred, threshold=None if args.top_k else thr, top_k=args.top_k)
        print("\nTop 15 areas by predicted risk:")
        print(pred[["rank", "analysis_area_code", "risk"]].head(15).to_string(index=False))
        print("\nFlagged areas:")
        print(flagged.to_string(index=False))


if __name__ == "__main__":
    _main()
