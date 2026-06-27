"""
chapter4_figures.py
Figures for Chapter 4, rendered only from saved experiment artifacts
(experiment_outputs/) — no retraining. Each function reads its artifact, skips
with a note if it is missing, renders inline and saves a PNG to FIG_DIR.

Artifacts:
  CSVs : E1_summary, E1_shap_source_importance, E1_shap_feature_importance,
         E2_ablation, E2_degradation_curve, E2_indicator_vs_dropout,
         E3_window_summary
  PKLs : E1_results_full, E2_train_full_full (+ _df_test for the map),
         E3_window_<N>w_full
"""
from __future__ import annotations
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (precision_recall_curve, roc_curve,
                             average_precision_score, roc_auc_score)
from sklearn.calibration import calibration_curve
# --- portable import bootstrap (auto-added): make panel_config importable from any launcher ---
import sys as _sys, pathlib as _pl
for _d in _pl.Path(__file__).resolve().parents:
    if (_d / 'panel_config.py').exists():
        _sys.path.insert(0, str(_d)); break
# --- end bootstrap ---

from panel_config import PANEL_DIR

OUT = PANEL_DIR / "experiment_outputs"
FIG_DIR = OUT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ---- shared thesis style -------------------------------------------------
NAVY = "#1F3864"; BLUE = "#2E75B6"; ORANGE = "#C55A11"; GREEN = "#548235"
GREY = "#9AA0A6"; RED = "#C00000"; FAINT = "#CBD0D6"
PALETTE = [NAVY, ORANGE, GREEN, BLUE, "#9E480E", "#7030A0", GREY]
plt.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 220, "savefig.bbox": "tight",
    "font.size": 12, "axes.titlesize": 15, "axes.titleweight": "bold",
    "axes.labelsize": 12.5, "xtick.labelsize": 11, "ytick.labelsize": 11,
    "legend.fontsize": 10.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.18, "grid.linewidth": 0.8,
    "legend.frameon": False, "figure.autolayout": True,
})

def _title(ax, title, takeaway=None):
    """Bold title plus an italic one-line takeaway so the figure reads at a glance."""
    ax.set_title(title, pad=24 if takeaway else 12)
    if takeaway:
        ax.annotate(takeaway, xy=(0.0, 1.015), xycoords="axes fraction",
                    ha="left", va="bottom", fontsize=10.5, style="italic", color="#555")

def _save(fig, name):
    path = FIG_DIR / f"{name}.png"
    fig.savefig(path)
    print(f"  saved {path.name}")
    return path

def _load_pkl(name):
    p = OUT / name
    if not p.exists():
        print(f"[skip] {name} not found"); return None
    with open(p, "rb") as f:
        return pickle.load(f)

def _load_csv(name):
    p = OUT / name
    if not p.exists():
        print(f"[skip] {name} not found"); return None
    return pd.read_csv(p)

def _col(df, *candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None

# pretty source labels, shared across figures
# "fire history" here is the engineered rolling prior-4-week fire-count feature
# (a recency predictor), NOT the fire records being predicted — labelled explicitly
# so its low importance can't be misread as "the fire data doesn't matter".
FIRE_HIST = "lagged fire history (4-wk)"
SRC_LABEL = {"poi": "points-of-interest", "dld": "DLD sales", "dld_sales": "DLD sales",
             "rent": "rent", "traffic": "traffic", "weather": "weather",
             "population": "population", "fire_history": FIRE_HIST}
# feature-arm names as the chapter refers to them (not the internal codes)
ARM_LABEL = {"full_jin": "Full set", "faithful_cui": "Cui-faithful (no lagged fire history)",
             "firehistory_only": "Lagged fire history only", "no_dld": "− DLD sales",
             "no_rent": "− rent", "no_traffic": "− traffic", "no_weather": "− weather",
             "no_poi": "− points-of-interest", "no_pop": "− population"}
def _slabel(s): return SRC_LABEL.get(s, s)
def _albl(a):   return ARM_LABEL.get(a, a)
def _flabel(f):
    f = f[4:] if f.startswith("aux_") else f          # drop the internal aux_ prefix
    for pre, rep in (("wx_", "weather "), ("poi_", "POI "), ("dld_", "DLD ")):
        if f.startswith(pre):
            return (rep + f[len(pre):]).replace("_", " ")
    return f.replace("_", " ")
# model names spelled out as the chapter refers to them (not the short codes)
MODEL_LABEL = {"ensemble": "ensemble", "rf": "random forest", "gbdt": "gradient boosting",
               "xgb": "XGBoost", "lgbm": "LightGBM", "lr": "logistic reg."}
def _mlabel(m): return MODEL_LABEL.get(m, m)
def _snorm(s):  return "dld" if s == "dld_sales" else s   # unify the DLD key across E1/E2


# =========================================================================
# E1
# =========================================================================
def fig_e1_ensemble_vs_members(arm="full_jin"):
    e1 = _load_pkl("E1_results_full.pkl")
    if e1 is None or arm not in e1:
        print(f"[skip] arm {arm} unavailable"); return
    res = e1[arm]["results"].sort_values("test_pr_auc", ascending=True)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    colors = [GREEN if m == "ensemble" else (GREY if m == "lr" else NAVY) for m in res["model"]]
    ax.barh([_mlabel(m) for m in res["model"]], res["test_pr_auc"], color=colors)
    for y, v in enumerate(res["test_pr_auc"]):
        ax.text(v + max(res["test_pr_auc"]) * 0.012, y, f"{v:.4f}", va="center", fontsize=9.5)
    ax.set_xlabel("Test PR-AUC"); ax.set_xlim(0, max(res["test_pr_auc"]) * 1.18)
    _title(ax, "Ensemble vs individual models (full feature set)",
           "The PR-AUC-weighted ensemble (green) beats every member and the linear baseline (grey).")
    _save(fig, "E1_ensemble_vs_members"); plt.show()

def fig_e1_ablation_ranking():
    df = _load_csv("E1_summary.csv")
    if df is None: return
    prc = _col(df, "ensemble_pr_auc", "ensemble_test_pr_auc"); armc = _col(df, "arm")
    if prc is None or armc is None:
        print(f"[skip] E1_summary.csv columns: {list(df.columns)}"); return
    d = df.sort_values(prc, ascending=True)
    colors = [RED if a == "no_poi" else (GREEN if a in ("full_jin", "faithful_cui") else NAVY)
              for a in d[armc]]
    fig, ax = plt.subplots(figsize=(8.2, 5))
    ax.barh([_albl(a) for a in d[armc]], d[prc], color=colors)
    for y, v in enumerate(d[prc]):
        ax.text(v + max(d[prc]) * 0.012, y, f"{v:.4f}", va="center", fontsize=9.5)
    ax.set_xlabel("Ensemble test PR-AUC"); ax.set_xlim(0, max(d[prc]) * 1.18)
    _title(ax, "Feature-arm ablation ranking",
           "Removing points-of-interest (red) is the only single-source drop that clearly hurts.")
    _save(fig, "E1_ablation_ranking"); plt.show()

def fig_e1_shap_source():
    df = _load_csv("E1_shap_source_importance.csv")
    if df is None: return
    d = df.sort_values("pct_of_total", ascending=True)
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    colors = [GREEN if s == "poi" else (GREY if s == "fire_history" else NAVY) for s in d["source"]]
    ax.barh([_slabel(s) for s in d["source"]], d["pct_of_total"], color=colors)
    for y, v in enumerate(d["pct_of_total"]):
        ax.text(v + 0.6, y, f"{v:.1f}%", va="center", fontsize=9.5)
    ax.set_xlabel("Share of total mean |SHAP| (%)"); ax.set_xlim(0, max(d["pct_of_total"]) * 1.15)
    _title(ax, "Source-level SHAP importance",
           "Points-of-interest accounts for almost half of all attributed importance.")
    _save(fig, "E1_shap_source"); plt.show()

def fig_e1_shap_top_features(top=15):
    df = _load_csv("E1_shap_feature_importance.csv")
    if df is None: return
    d = df.sort_values("mean_abs_shap", ascending=False).head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.2, 5.6))
    ax.barh([_flabel(f) for f in d["feature"]], d["mean_abs_shap"], color=NAVY)
    ax.set_xlabel("Mean |SHAP|")
    _title(ax, f"Top {top} features by SHAP importance",
           "Top drivers are static context (POI, rent, population); the lagged-fire-history feature ranks 39th, off-chart.")
    _save(fig, "E1_shap_top_features"); plt.show()


# =========================================================================
# PR / ROC / calibration / threshold / score distribution
# =========================================================================
def _get_arm_preds(source="E1", arm="full_jin"):
    if source == "E1":
        d = _load_pkl("E1_results_full.pkl")
        if d is None or arm not in d: return None
        return d[arm]["predictions"]["test"], d[arm]["y"]["test"]
    p = _load_pkl(f"{source}.pkl")
    if p is None: return None
    return p["predictions"]["test"], p["y"]["test"]

def _maxf1_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / (prec + rec + 1e-12)
    i = int(np.nanargmax(f1[:-1])) if len(f1) > 1 else 0
    return float(thr[i])

def fig_pr_curves(source="E1", arm="full_jin", title=None):
    got = _get_arm_preds(source, arm)
    if got is None: return
    preds, y = got
    fig, ax = plt.subplots(figsize=(7.6, 6))
    for i, m in enumerate([m for m in ["ensemble", "rf", "gbdt", "xgb", "lgbm", "lr"] if m in preds]):
        prec, rec, _ = precision_recall_curve(y, preds[m]); ap = average_precision_score(y, preds[m])
        ax.plot(rec, prec, lw=3 if m == "ensemble" else 1.3,
                ls="--" if m == "lr" else "-",
                color=NAVY if m == "ensemble" else PALETTE[(i + 1) % len(PALETTE)],
                alpha=1.0 if m == "ensemble" else 0.75, label=f"{_mlabel(m)} (AP={ap:.3f})")
    base = float(y.mean())
    ax.axhline(base, color=GREY, ls=":", lw=1.2, label=f"base rate ({base:.3f})")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_xlim(0, 1)
    ax.set_ylim(0, max(0.3, base * 4)); ax.legend(loc="upper right")
    _title(ax, title or "Precision–recall curves (full feature set)",
           "Ensemble (bold) dominates through the body of the curve.")
    _save(fig, f"PR_curves_{source}_{arm}"); plt.show()

def fig_roc_curves(source="E1", arm="full_jin", title=None):
    got = _get_arm_preds(source, arm)
    if got is None: return
    preds, y = got
    fig, ax = plt.subplots(figsize=(7, 6))
    for i, m in enumerate([m for m in ["ensemble", "rf", "gbdt", "xgb", "lgbm", "lr"] if m in preds]):
        fpr, tpr, _ = roc_curve(y, preds[m]); auc = roc_auc_score(y, preds[m])
        ax.plot(fpr, tpr, lw=3 if m == "ensemble" else 1.3,
                color=NAVY if m == "ensemble" else PALETTE[(i + 1) % len(PALETTE)],
                alpha=1.0 if m == "ensemble" else 0.75, label=f"{_mlabel(m)} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], color=GREY, ls=":", lw=1.2, label="chance")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.legend(loc="lower right")
    _title(ax, title or "ROC curves (full feature set)",
           "Every model is well above chance; the ensemble ranks highest.")
    _save(fig, f"ROC_curves_{source}_{arm}"); plt.show()

def fig_calibration(source="E1", arm="full_jin"):
    got = _get_arm_preds(source, arm)
    if got is None: return
    preds, y = got
    fig, ax = plt.subplots(figsize=(6.6, 6.4))
    hi = 0.0
    for i, m in enumerate(["ensemble", "rf", "lr"]):
        if m not in preds: continue
        frac, mean_pred = calibration_curve(y, preds[m], n_bins=10, strategy="quantile")
        ax.plot(mean_pred, frac, marker="o", lw=1.8, color=PALETTE[i], label=_mlabel(m))
        hi = max(hi, mean_pred.max(), frac.max())
    mx = min(hi * 1.08, 0.16)           # tighten to where the data actually live
    ax.plot([0, mx], [0, mx], color=GREY, ls=":", lw=1.2, label="perfect")
    ax.set_xlim(0, mx); ax.set_ylim(0, mx); ax.set_aspect("equal")
    ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Observed frequency")
    ax.legend(loc="upper left")
    _title(ax, "Reliability (calibration) curve",
           "The ensemble tracks the diagonal — well-calibrated across the populated score range.")
    _save(fig, f"calibration_{source}_{arm}"); plt.show()

def fig_threshold_analysis(source="E1", arm="full_jin"):
    got = _get_arm_preds(source, arm)
    if got is None: return
    preds, y = got
    p = preds["ensemble"]
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / (prec + rec + 1e-12)
    best = int(np.nanargmax(f1[:-1])) if len(f1) > 1 else 0
    xmax = float(np.quantile(p, 0.995))            # cut the noisy tail where few cases score
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(thr, prec[:-1], color=NAVY, lw=1.8, label="precision")
    ax.plot(thr, rec[:-1], color=ORANGE, lw=1.8, label="recall")
    ax.plot(thr, f1[:-1], color=GREEN, lw=1.8, label="F1")
    ax.axvline(thr[best], color=RED, ls=":", lw=1.4, label=f"max-F1 threshold = {thr[best]:.3f}")
    ax.set_xlim(0, xmax); ax.set_xlabel("Decision threshold"); ax.set_ylabel("Score")
    ax.legend(loc="upper right")
    _title(ax, "Precision / recall / F1 vs decision threshold",
           "Operating point maximises F1 near 0.07; the axis stops where cases become too sparse to be meaningful.")
    _save(fig, f"threshold_{source}_{arm}"); plt.show()
    return float(thr[best])

def fig_score_distribution(source="E1", arm="full_jin"):
    got = _get_arm_preds(source, arm)
    if got is None: return
    preds, y = got
    p = preds["ensemble"]; thr = _maxf1_threshold(y, p)
    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    bins = np.linspace(0, np.quantile(p, 0.999), 45)
    ax.hist(p[y == 0], bins=bins, alpha=0.6, color=NAVY, label="no fire", density=True)
    ax.hist(p[y == 1], bins=bins, alpha=0.6, color=ORANGE, label="fire", density=True)
    ax.axvline(thr, color=RED, ls=":", lw=1.4, label=f"operating threshold ({thr:.3f})")
    ax.set_xlabel("Predicted ensemble risk score"); ax.set_ylabel("Density"); ax.legend()
    _title(ax, "Risk-score separability by actual class",
           "Fire weeks skew to higher scores; the dotted line is the chosen operating threshold.")
    _save(fig, f"score_dist_{source}_{arm}"); plt.show()


# =========================================================================
# E2
# =========================================================================
def fig_e2_ablation():
    df = _load_csv("E2_ablation.csv")
    if df is None: return
    d = df[df.strategy == "indicator"].sort_values("pct_pr_auc_retained", ascending=True)
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    colors = [RED if v < 80 else (NAVY if v < 99 else GREEN) for v in d["pct_pr_auc_retained"]]
    ax.barh([_slabel(s) for s in d["source"]], d["pct_pr_auc_retained"], color=colors)
    ax.axvline(100, color=GREY, ls=":", lw=1.2)
    for y, v in enumerate(d["pct_pr_auc_retained"]):
        ax.text(v + 0.5, y, f"{v:.0f}%", va="center", fontsize=9.5)
    ax.set_xlabel("% of oracle PR-AUC retained when source fully absent")
    _title(ax, "Performance retained under full-source ablation",
           "Losing points-of-interest keeps only ~73%; the other sources are near-neutral.")
    _save(fig, "E2_ablation_retained"); plt.show()

def fig_e2_degradation():
    df = _load_csv("E2_degradation_curve.csv")
    if df is None: return
    oracle = df[df.rate == 0]["pr_auc"].max()
    emph = {"poi": RED, "population": ORANGE}        # the two that decline steeply
    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    for s in df["source"].unique():
        d = df[df.source == s].sort_values("rate")
        c = emph.get(s, FAINT); lead = s in emph
        ax.plot(d["rate"] * 100, d["pr_auc"], marker="o", ms=4,
                lw=2.6 if lead else 1.4, color=c, zorder=3 if lead else 2,
                label=_slabel(s) if lead else None)
    ax.axhline(oracle, ls="--", color=GREY, lw=1.2, label="oracle (no missingness)")
    ax.set_xlabel("Missingness rate (% of test rows)"); ax.set_ylabel("Ensemble PR-AUC")
    ax.legend(loc="lower left")
    _title(ax, "Graceful degradation under inference-time missingness",
           "Points-of-interest and population decline steeply; other sources (grey) barely move.")
    _save(fig, "E2_degradation"); plt.show()

def fig_e2_indicator_vs_dropout():
    df = _load_csv("E2_indicator_vs_dropout.csv")
    if df is None: return
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    x = np.arange(len(df)); w = 0.36
    b1 = ax.bar(x - w / 2, df["indicator_pr_auc"], w, color=NAVY, label="indicator")
    b2 = ax.bar(x + w / 2, df["dropout_pr_auc"], w, color=ORANGE, label="dropout")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{b.get_height():.4f}",
                ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels([_slabel(s) for s in df["source"]])
    ax.set_ylabel("PR-AUC"); ax.set_ylim(0, max(df[["indicator_pr_auc", "dropout_pr_auc"]].max()) * 1.18)
    ax.legend(loc="upper right")
    _title(ax, "Indicator vs dropout strategy",
           "Axis starts at zero: the two strategies are practically identical for every source.")
    _save(fig, "E2_indicator_vs_dropout"); plt.show()


# =========================================================================
# E3
# =========================================================================
def fig_e3_window_curve():
    df = _load_csv("E3_window_summary.csv")
    if df is None: return
    d = df.sort_values("window_weeks")
    best = d.loc[d["ensemble_test_pr_auc"].idxmax()]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(d["window_weeks"], d["ensemble_test_pr_auc"], marker="o", lw=2.4, color=NAVY, label="ensemble")
    ax.plot(d["window_weeks"], d["lr_baseline_pr_auc"], marker="s", ls="--", lw=1.2, color=GREY, label="LR baseline")
    ax.axvline(best["window_weeks"], color=RED, ls=":", lw=1.4, label=f"optimum {int(best['window_weeks'])}w")
    ax.annotate(f"{best['ensemble_test_pr_auc']:.4f}",
                xy=(best["window_weeks"], best["ensemble_test_pr_auc"]),
                xytext=(8, 6), textcoords="offset points", fontsize=9.5, color=NAVY)
    ax.set_xlabel("Training-window length (weeks, anchored to the end of the training period)")
    ax.set_ylabel("Test PR-AUC (2025)"); ax.legend(loc="center right")
    _title(ax, "Performance vs training-window length",
           "Shortest window (52w) is best; a 2–3 year trough partially recovers at four.")
    _save(fig, "E3_window_curve"); plt.show()

def fig_e3_pr_curves_by_window(windows=(52, 104, 209)):
    fig, ax = plt.subplots(figsize=(7.6, 6)); plotted = 0; base = None
    for i, w in enumerate(windows):
        p = _load_pkl(f"E3_window_{w}w_full.pkl")
        if p is None: continue
        preds, y = p["predictions"]["test"], p["y"]["test"]; base = float(y.mean())
        prec, rec, _ = precision_recall_curve(y, preds["ensemble"])
        ap = average_precision_score(y, preds["ensemble"])
        ax.plot(rec, prec, lw=2.2, color=PALETTE[i % len(PALETTE)], label=f"{w}w (AP={ap:.3f})")
        plotted += 1
    if plotted == 0:
        plt.close(fig); print("[skip] no E3 window pickles"); return
    if base is not None:
        ax.axhline(base, color=GREY, ls=":", lw=1.2, label=f"base rate ({base:.3f})")
    ax.set_xlim(0, 1); ax.set_ylim(0, 0.3)
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.legend(loc="upper right")
    _title(ax, "Ensemble PR curves by training-window length",
           "The shortest window lifts precision through the usable operating region.")
    _save(fig, "E3_pr_curves_by_window"); plt.show()


# =========================================================================
# Cross-experiment synthesis
# =========================================================================
def fig_synthesis_source_agreement():
    """E1 SHAP importance vs E2 missingness loss, both normalised, ranked together."""
    shap = _load_csv("E1_shap_source_importance.csv")
    abl = _load_csv("E2_ablation.csv")
    if shap is None or abl is None: return
    s = shap[["source", "pct_of_total"]].copy()
    s["source"] = s["source"].map(_snorm)                       # unify dld_sales -> dld
    s["shap_norm"] = s["pct_of_total"] / s["pct_of_total"].max()
    a = abl[abl.strategy == "indicator"][["source", "pr_auc_drop_vs_oracle"]].copy()
    a["source"] = a["source"].map(_snorm)
    a["loss_norm"] = a["pr_auc_drop_vs_oracle"].clip(lower=0)
    a["loss_norm"] = a["loss_norm"] / a["loss_norm"].max() if a["loss_norm"].max() > 0 else 0
    m = (s[["source", "shap_norm"]].merge(a[["source", "loss_norm"]], on="source", how="outer")
         .fillna(0).sort_values("shap_norm"))
    fig, ax = plt.subplots(figsize=(8.6, 5)); yy = np.arange(len(m)); h = 0.38
    ax.barh(yy + h / 2, m["shap_norm"], h, color=NAVY, label="E1 SHAP importance (norm.)")
    ax.barh(yy - h / 2, m["loss_norm"], h, color=ORANGE, label="E2 missingness loss (norm.)")
    ax.set_yticks(yy); ax.set_yticklabels([_slabel(s) for s in m["source"]])
    ax.set_xlabel("Normalised importance / loss (0–1)"); ax.legend(loc="lower right")
    _title(ax, "Two independent methods agree on source ordering",
           "SHAP importance (E1) and missingness loss (E2) rank the data sources alike.")
    _save(fig, "synthesis_source_agreement"); plt.show()


# =========================================================================
# Spatial: choropleth PNG + interactive HTML
# =========================================================================
def _per_area_risk(source_pkl="E2_train_full_full.pkl", week=None, agg="mean"):
    p = _load_pkl(source_pkl)
    if p is None or "_df_test" not in p:
        print("[skip] no _df_test for spatial join"); return None
    dft = p["_df_test"].copy()
    dft["risk"] = p["predictions"]["test"]["ensemble"]
    if week is not None:
        dft = dft[dft["week_index"] == week]
        if len(dft) == 0:
            print(f"[skip] no rows for week {week}"); return None
    g = dft.groupby("analysis_area_code")["risk"].agg(agg).reset_index()
    g["analysis_area_code"] = g["analysis_area_code"].astype(str)
    return g

def _find_join_col(gdf, risk_codes):
    if "analysis_area_code" in gdf.columns and \
       len(set(gdf["analysis_area_code"].astype(str)) & risk_codes) > 0:
        return "analysis_area_code"
    for c in gdf.columns:
        if c == "geometry":
            continue
        try:
            if len(set(gdf[c].astype(str)) & risk_codes) > 0:
                return c
        except Exception:
            continue
    return None

def fig_spatial_choropleth(geojson_path=None, source_pkl="E2_train_full_full.pkl",
                           week=None, legend=True, focus="main", drop_areas=None):
    """focus='main' crops to the urban core (Hatta exclave excluded from the view)."""
    import geopandas as gpd
    from panel_config import PATH_GEOJSON
    gj = Path(geojson_path or PATH_GEOJSON)
    if not gj.exists():
        print(f"[skip] geojson not found at {gj}"); return
    risk = _per_area_risk(source_pkl, week=week)
    if risk is None: return
    gdf = gpd.read_file(gj)
    risk_codes = set(risk["analysis_area_code"])
    join_col = _find_join_col(gdf, risk_codes)
    if join_col is None:
        print(f"[skip] no matching geojson key; cols: {list(gdf.columns)}"); return
    gdf[join_col] = gdf[join_col].astype(str)
    if drop_areas:
        gdf = gdf[~gdf[join_col].isin(set(drop_areas))]
    merged = gdf.merge(risk, left_on=join_col, right_on="analysis_area_code", how="left",
                       suffixes=("", "_risk"))
    print(f"  spatial join on '{join_col}': {merged['risk'].notna().sum()}/{len(gdf)} matched")

    # robust colour scale: clip at the 99th percentile so one hot area
    # doesn't wash the rest into the pale end
    vhi = float(np.nanpercentile(merged["risk"], 99))
    fig, ax = plt.subplots(figsize=(9, 9))
    merged.plot(column="risk", cmap="OrRd", legend=legend, ax=ax, vmin=0, vmax=vhi,
                missing_kwds={"color": "#eeeeee", "label": "no data"},
                edgecolor="white", linewidth=0.3,
                legend_kwds={"shrink": 0.5, "label": "Predicted fire risk"} if legend else None)
    if focus == "main":
        cx, cy = merged.geometry.centroid.x, merged.geometry.centroid.y
        xmin, xmax = cx.quantile(0.02), cx.quantile(0.80)
        ymin, ymax = cy.quantile(0.05), cy.quantile(0.98)
        px, py = (xmax - xmin) * 0.08, (ymax - ymin) * 0.08
        ax.set_xlim(xmin - px, xmax + px); ax.set_ylim(ymin - py, ymax + py)
    elif isinstance(focus, (tuple, list)) and len(focus) == 4:
        ax.set_xlim(focus[0], focus[1]); ax.set_ylim(focus[2], focus[3])
    ax.set_title("Predicted fire risk by analysis area"
                 + (f" (week {week})" if week else " (test-period mean)"),
                 weight="bold", pad=24)
    ax.annotate("Risk concentrates in the dense central districts; far Hatta exclave cropped from view.",
                xy=(0.0, 1.015), xycoords="axes fraction", ha="left", va="bottom",
                fontsize=10.5, style="italic", color="#555")
    ax.axis("off")
    _save(fig, "spatial_choropleth"); plt.show()
    return merged, join_col

def map_interactive_html(geojson_path=None, source_pkl="E2_train_full_full.pkl",
                         week=None, out_html=None):
    import geopandas as gpd, folium, branca
    from panel_config import PATH_GEOJSON
    gj = Path(geojson_path or PATH_GEOJSON)
    if not gj.exists():
        print(f"[skip] geojson not found at {gj}"); return
    risk = _per_area_risk(source_pkl, week=week)
    if risk is None: return
    gdf = gpd.read_file(gj)
    join_col = _find_join_col(gdf, set(risk["analysis_area_code"]))
    if join_col is None:
        print(f"[skip] no matching key; cols: {list(gdf.columns)}"); return
    gdf[join_col] = gdf[join_col].astype(str)
    merged = gdf.merge(risk, left_on=join_col, right_on="analysis_area_code", how="left",
                       suffixes=("", "_risk")).to_crs(epsg=4326)
    c = merged.geometry.centroid
    m = folium.Map(location=[c.y.mean(), c.x.mean()], zoom_start=11, tiles="cartodbpositron")
    vmax = merged["risk"].max() or 1.0
    cmap = branca.colormap.linear.OrRd_09.scale(0, vmax); cmap.caption = "Predicted fire risk"
    def style(feat):
        v = feat["properties"].get("risk")
        return {"fillColor": cmap(v) if v is not None else "#eeeeee",
                "color": "white", "weight": 0.5, "fillOpacity": 0.75}
    folium.GeoJson(merged.__geo_interface__, style_function=style,
                   tooltip=folium.GeoJsonTooltip(fields=[join_col, "risk"],
                       aliases=["area", "risk"], localize=True)).add_to(m)
    cmap.add_to(m)
    path = Path(out_html or (FIG_DIR / "spatial_risk_interactive.html"))
    m.save(str(path)); print(f"  saved {path.name}")
    return m
