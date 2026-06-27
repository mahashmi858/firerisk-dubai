"""
harness.py
Reusable modelling harness for the SCBUFRA-Dubai fire-risk dissertation.

Built once, called by all three experiments as thin configs. Implements:
  - temporal slicing into train (0..208) / val 2024 (209..260) / test 2025 (261..312)
  - expanding-window forward-chaining CV WITHIN the train region (model selection)
  - exhaustive grid search over the locked search spaces, scored by mean fold PR-AUC
  - inverse-frequency class weighting (balanced / scale_pos_weight)
  - refit each model on all of 0..208 at its best config
  - isotonic calibration on the 2024 validation slice
  - PR-AUC weighted ensemble over the four tree models (LR is standalone baseline)
  - test-once on 2025: PR-AUC + ROC-AUC, bootstrap 95% CIs on PR-AUC diffs,
    DeLong on paired ROC-AUC as secondary

No imputation anywhere: the modelling matrix is dense after the structural-
absence 0-fill (tierAB_5). All five models see identical dense inputs.

Leakage discipline (hard asserts, project precedent):
  - train/val/test week ranges must not overlap
  - every CV fold must be forward-only (max train week < min val week)
  - the harness records and prints the exact week ranges it used

Import:  from harness import run_experiment, load_matrix
Usage :  res = run_experiment(feature_cols=[...], config=ExperimentConfig(...))
"""
from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field
from itertools import product

# Cosmetic only: LightGBM/sklearn warns when fitted on named columns then
# predicted on a bare ndarray. The harness keeps column order fixed between
# fit and predict (same feature_cols list), so the warning is safe to silence.
warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names",
    category=UserWarning,
)
# Cosmetic only: with StandardScaler in front of LR, lbfgs converges; any
# residual convergence chatter on thin feature arms is not informative.
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV


def _calibrate_prefit(base_model, X_cal, y_cal, method="isotonic"):
    """
    Isotonic-calibrate an ALREADY-FITTED model on a held slice, across the
    sklearn API change at 1.6:
      - sklearn >= 1.6 : wrap in FrozenEstimator, then CalibratedClassifierCV
      - sklearn <  1.6 : CalibratedClassifierCV(base, cv='prefit')
    Either way the base model is not refitted; only the calibrator is fit on
    the held slice.
    """
    try:
        from sklearn.frozen import FrozenEstimator  # 1.6+
        cal = CalibratedClassifierCV(FrozenEstimator(base_model), method=method)
        cal.fit(X_cal, y_cal)
        return cal
    except ImportError:
        cal = CalibratedClassifierCV(base_model, method=method, cv="prefit")
        cal.fit(X_cal, y_cal)
        return cal
from sklearn.metrics import average_precision_score, roc_auc_score
from scipy import stats

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
# --- portable import bootstrap (auto-added): make panel_config importable from any launcher ---
import sys as _sys, pathlib as _pl
for _d in _pl.Path(__file__).resolve().parents:
    if (_d / 'panel_config.py').exists():
        _sys.path.insert(0, str(_d)); break
# --- end bootstrap ---

from panel_config import (
    OUT_MATRIX, SEED,
    VAL_WEEK_START, TEST_WEEK_START, TRAIN_WEEK_END_EXCL,
    N_CV_FOLDS, CV_SCHEME, N_BOOTSTRAP, CI_ALPHA,
    KEY_COLS, TARGET_BINARY,
    ENSEMBLE_MODELS, BASELINE_MODELS, ALL_MODELS,
    SEARCH_SPACES, LR_CONFIG,
)

rng_global = np.random.default_rng(SEED)


# ---------------------------------------------------------------------
# 1. Experiment configuration object
# ---------------------------------------------------------------------
@dataclass
class ExperimentConfig:
    """Thin description of one experiment run over the shared harness."""
    name: str
    feature_cols: list[str]
    models: list[str] = field(default_factory=lambda: list(ALL_MODELS))
    fast_dev: bool = False          # subsample the grid for plumbing tests
    fast_dev_cap: int = 2           # configs per model when fast_dev
    verbose: bool = True
    autosave: bool = False          # write outputs to disk on completion


# ---------------------------------------------------------------------
# 2. Data loading and temporal slicing
# ---------------------------------------------------------------------
def load_matrix(path=OUT_MATRIX) -> pd.DataFrame:
    df = pd.read_parquet(path)
    assert TARGET_BINARY in df.columns, f"{TARGET_BINARY} missing"
    assert df[df.columns.difference([TARGET_BINARY])].isna().sum().sum() == 0 or \
        df.isna().sum().sum() == 0, "matrix should be dense (run tierAB_5 0-fill first)"
    return df


def temporal_split(df: pd.DataFrame):
    """Return boolean masks for train / val / test by week_index, with asserts."""
    wk = df["week_index"]
    m_train = wk < TRAIN_WEEK_END_EXCL                      # 0..208
    m_val   = (wk >= VAL_WEEK_START) & (wk < TEST_WEEK_START)  # 209..260
    m_test  = wk >= TEST_WEEK_START                          # 261..312

    # hard leakage gate: ranges disjoint and correctly ordered
    assert not (m_train & m_val).any()
    assert not (m_train & m_test).any()
    assert not (m_val & m_test).any()
    assert (m_train | m_val | m_test).all(), "every row must land in one split"
    assert df.loc[m_train, "week_index"].max() < df.loc[m_val, "week_index"].min()
    assert df.loc[m_val, "week_index"].max() < df.loc[m_test, "week_index"].min()
    return m_train, m_val, m_test


# ---------------------------------------------------------------------
# 3. Expanding-window forward-chaining folds within the train region
# ---------------------------------------------------------------------
def forward_chaining_folds(train_weeks: np.ndarray, k=N_CV_FOLDS):
    """
    Expanding-window forward-chaining over the sorted unique train weeks.
    Returns a list of (train_week_set, val_week_set). Each val block is a
    contiguous tail segment; the train block is everything strictly before it.
    Guarantees forward-only: max(train) < min(val) in every fold.
    """
    weeks = np.sort(np.unique(train_weeks))
    n = len(weeks)
    block = n // (k + 1)
    assert block >= 1, f"too few train weeks ({n}) for {k} folds"
    folds = []
    for i in range(1, k + 1):
        val_start = n - (k - i + 1) * block
        val_end = val_start + block
        tr = weeks[:val_start]
        va = weeks[val_start:val_end]
        assert tr.max() < va.min(), "fold is not forward-only"
        folds.append((set(tr.tolist()), set(va.tolist())))
    return folds


# ---------------------------------------------------------------------
# 4. Model factories (class weighting applied per fit from the data)
# ---------------------------------------------------------------------
def _pos_weight(y) -> float:
    """Inverse-frequency weight for the positive class (scale_pos_weight)."""
    pos = int(np.sum(y == 1))
    neg = int(np.sum(y == 0))
    return (neg / pos) if pos > 0 else 1.0


def make_model(kind: str, params: dict, y_train):
    spw = _pos_weight(y_train)
    if kind == "lr":
        # Standardise features for the linear baseline so lbfgs converges.
        # Only LR is scaled; the four tree models are scale-invariant and are
        # left on raw features. Scaling is fit inside the pipeline, so it is
        # learned on each training fold only (no leakage from val/test).
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight="balanced", random_state=SEED, **LR_CONFIG),
        )
    if kind == "rf":
        return RandomForestClassifier(class_weight="balanced", random_state=SEED,
                                      n_jobs=-1, **params)
    if kind == "gbdt":
        # sklearn GradientBoosting has no class_weight; imbalance handled via
        # sample_weight at fit time (see fit_model).
        return GradientBoostingClassifier(random_state=SEED, **params)
    if kind == "xgb":
        return XGBClassifier(scale_pos_weight=spw, random_state=SEED,
                             tree_method="hist", eval_metric="aucpr",
                             n_jobs=-1, **params)
    if kind == "lgbm":
        return LGBMClassifier(class_weight="balanced", random_state=SEED,
                              n_jobs=-1, verbosity=-1, **params)
    raise ValueError(f"unknown model kind: {kind}")


def fit_model(kind, params, X, y):
    model = make_model(kind, params, y)
    if kind == "gbdt":
        # inverse-frequency sample weights to mimic balanced weighting
        spw = _pos_weight(y)
        sw = np.where(y == 1, spw, 1.0)
        model.fit(X, y, sample_weight=sw)
    else:
        model.fit(X, y)
    return model


def predict_proba_pos(model, X) -> np.ndarray:
    return model.predict_proba(X)[:, 1]


# ---------------------------------------------------------------------
# 5. Grid construction
# ---------------------------------------------------------------------
def iter_grid(space: dict):
    keys = list(space.keys())
    for combo in product(*[space[k] for k in keys]):
        yield dict(zip(keys, combo))


def model_grid(kind: str, fast_dev=False, cap=2):
    if kind == "lr":
        return [dict(LR_CONFIG)]  # not searched
    grid = list(iter_grid(SEARCH_SPACES[kind]))
    if fast_dev:
        # Clamp both the NUMBER and the COST of configs so plumbing tests are
        # genuinely fast (a capped grid could otherwise still grab a 1000-tree
        # forest). Force small estimator counts / shallow depth where present.
        grid = grid[:cap]
        clamp = {"n_estimators": 50, "max_depth": 4, "num_leaves": 15}
        grid = [{**g, **{k: v for k, v in clamp.items() if k in g}} for g in grid]
    return grid


# Progress is streamed as plain newline-terminated lines from select_hyperparams.
# (A tqdm bar can't animate through papermill, which captures output line-by-line,
#  so it would just look frozen — a periodic printed tick is honest and readable.)
_PROGRESS_EVERY_SEC = 10.0


# ---------------------------------------------------------------------
# 6. Hyperparameter selection by forward-chaining CV (mean fold PR-AUC)
# ---------------------------------------------------------------------
def select_hyperparams(kind, df_train, feature_cols, folds, fast_dev, cap, verbose):
    grid = model_grid(kind, fast_dev=fast_dev, cap=cap)
    wk = df_train["week_index"].to_numpy()
    X_all = df_train[feature_cols].to_numpy()
    y_all = df_train[TARGET_BINARY].to_numpy()

    n = len(grid)
    best = {"params": None, "mean_pr_auc": -np.inf, "fold_scores": None}
    t_start = t_last = time.time()
    for j, params in enumerate(grid, 1):
        scores = []
        for tr_set, va_set in folds:
            tr_mask = np.isin(wk, list(tr_set))
            va_mask = np.isin(wk, list(va_set))
            model = fit_model(kind, params, X_all[tr_mask], y_all[tr_mask])
            p = predict_proba_pos(model, X_all[va_mask])
            scores.append(average_precision_score(y_all[va_mask], p))
        mean_score = float(np.mean(scores))
        if mean_score > best["mean_pr_auc"]:
            best = {"params": params, "mean_pr_auc": mean_score,
                    "fold_scores": [float(s) for s in scores]}
        # stream a moving progress tick (~every 10s), plus a final one
        now = time.time()
        if verbose and (now - t_last >= _PROGRESS_EVERY_SEC or j == n):
            print(f"    {kind}: {j}/{n} configs | best PR-AUC={best['mean_pr_auc']:.4f}"
                  f" | {now - t_start:4.0f}s elapsed", flush=True)
            t_last = now
    if verbose:
        print(f"    [{kind}] best mean fold PR-AUC = {best['mean_pr_auc']:.4f} "
              f"over {n} configs -> {best['params']}", flush=True)
    return best


# ---------------------------------------------------------------------
# 7. DeLong test for two correlated ROC-AUCs (secondary metric)
# ---------------------------------------------------------------------
def _compute_midrank(x):
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=float)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    T2 = np.empty(N, dtype=float)
    T2[J] = T
    return T2


def delong_roc_test(y_true, p1, p2):
    """
    Two-sided DeLong test for the difference between two correlated ROC-AUCs.
    Returns (auc1, auc2, z, p_value). y_true in {0,1}.
    """
    order = (-y_true).argsort(kind="mergesort")  # positives first
    label = y_true[order]
    preds = np.vstack([p1[order], p2[order]])
    m = int(label.sum())            # positives
    n = len(label) - m              # negatives
    pos = preds[:, :m]
    neg = preds[:, m:]
    k = 2
    tx = np.empty([k, m]); ty = np.empty([k, n]); tz = np.empty([k, m + n])
    for r in range(k):
        tx[r] = _compute_midrank(pos[r]); ty[r] = _compute_midrank(neg[r])
        tz[r] = _compute_midrank(preds[r])
    aucs = (tz[:, :m].sum(axis=1) / m - (m + 1.0) / 2.0) / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    # np.cov with rowvar=True on a (2, N) array returns a 2x2 matrix, but can
    # collapse to scalar in degenerate cases; force 2x2.
    sx = np.atleast_2d(np.cov(v01))
    sy = np.atleast_2d(np.cov(v10))
    if sx.shape != (2, 2):
        sx = sx.reshape(2, 2)
    if sy.shape != (2, 2):
        sy = sy.reshape(2, 2)
    s = sx / m + sy / n
    L = np.array([[1.0, -1.0]])
    var = float((L @ s @ L.T).ravel()[0])
    if var <= 0:
        return float(aucs[0]), float(aucs[1]), 0.0, 1.0
    z = float((aucs[0] - aucs[1]) / np.sqrt(var))
    pval = float(2 * (1 - stats.norm.cdf(abs(z))))
    return float(aucs[0]), float(aucs[1]), z, pval


# ---------------------------------------------------------------------
# 8. Bootstrap CI on a PR-AUC difference (paired, resample test rows)
# ---------------------------------------------------------------------
def bootstrap_pr_auc_diff(y, p_a, p_b, n_boot=N_BOOTSTRAP, alpha=CI_ALPHA, seed=SEED):
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = np.empty(n_boot)
    idx_all = np.arange(n)
    for b in range(n_boot):
        idx = rng.choice(idx_all, size=n, replace=True)
        yb = y[idx]
        if yb.sum() == 0 or yb.sum() == len(yb):
            diffs[b] = np.nan
            continue
        diffs[b] = (average_precision_score(yb, p_a[idx]) -
                    average_precision_score(yb, p_b[idx]))
    diffs = diffs[~np.isnan(diffs)]
    lo = float(np.quantile(diffs, alpha / 2))
    hi = float(np.quantile(diffs, 1 - alpha / 2))
    point = float(average_precision_score(y, p_a) - average_precision_score(y, p_b))
    return {"point": point, "ci_low": lo, "ci_high": hi,
            "excludes_zero": (lo > 0) or (hi < 0)}


# ---------------------------------------------------------------------
# 9. The harness entry point
# ---------------------------------------------------------------------
def run_experiment(config: ExperimentConfig, df: pd.DataFrame | None = None):
    if df is None:
        df = load_matrix()
    feats = config.feature_cols
    missing = [c for c in feats if c not in df.columns]
    assert not missing, f"feature columns missing from matrix: {missing}"
    assert TARGET_BINARY not in feats, "target leaked into feature_cols"
    for kc in KEY_COLS:
        assert kc not in feats, f"key {kc} leaked into feature_cols"

    log = print if config.verbose else (lambda *a, **k: None)
    log("=" * 70)
    log(f"EXPERIMENT: {config.name}   (fast_dev={config.fast_dev})")
    log(f"features: {len(feats)}   models: {config.models}")
    log("=" * 70)

    m_train, m_val, m_test = temporal_split(df)
    df_tr, df_va, df_te = df[m_train], df[m_val], df[m_test]
    log(f"train weeks {df_tr.week_index.min()}..{df_tr.week_index.max()} "
        f"rows={len(df_tr):,} pos={int(df_tr[TARGET_BINARY].sum()):,}")
    log(f"val   weeks {df_va.week_index.min()}..{df_va.week_index.max()} "
        f"rows={len(df_va):,} pos={int(df_va[TARGET_BINARY].sum()):,}")
    log(f"test  weeks {df_te.week_index.min()}..{df_te.week_index.max()} "
        f"rows={len(df_te):,} pos={int(df_te[TARGET_BINARY].sum()):,}")

    folds = forward_chaining_folds(df_tr["week_index"].to_numpy(), k=N_CV_FOLDS)
    log(f"forward-chaining folds ({CV_SCHEME}, k={N_CV_FOLDS}):")
    for i, (tr, va) in enumerate(folds, 1):
        log(f"  fold {i}: train<= {max(tr)}  val {min(va)}..{max(va)}")

    X_tr = df_tr[feats].to_numpy(); y_tr = df_tr[TARGET_BINARY].to_numpy()
    X_va = df_va[feats].to_numpy(); y_va = df_va[TARGET_BINARY].to_numpy()
    X_te = df_te[feats].to_numpy(); y_te = df_te[TARGET_BINARY].to_numpy()

    selected, fitted, calibrated = {}, {}, {}
    val_pred, test_pred = {}, {}
    val_pr_auc = {}

    # ---- per-model: select -> refit on 0..208 -> calibrate on 2024 ----
    for kind in config.models:
        log(f"\n-- {kind} --")
        best = select_hyperparams(kind, df_tr, feats, folds,
                                  config.fast_dev, config.fast_dev_cap, config.verbose)
        selected[kind] = best

        base = fit_model(kind, best["params"], X_tr, y_tr)
        fitted[kind] = base

        # isotonic calibration using the held 2024 slice (model already fitted)
        cal = _calibrate_prefit(base, X_va, y_va, method="isotonic")
        calibrated[kind] = cal

        # predictions: calibrated probabilities
        val_pred[kind] = cal.predict_proba(X_va)[:, 1]
        test_pred[kind] = cal.predict_proba(X_te)[:, 1]
        val_pr_auc[kind] = float(average_precision_score(y_va, val_pred[kind]))
        log(f"    val PR-AUC (calibrated) = {val_pr_auc[kind]:.4f}")

    # ---- PR-AUC weighted ensemble over the FOUR TREE MODELS only ----
    tree_members = [m for m in ENSEMBLE_MODELS if m in config.models]
    w_raw = np.array([val_pr_auc[m] for m in tree_members], dtype=float)
    weights = w_raw / w_raw.sum()
    log(f"\nensemble members (Cui-faithful, trees only): {tree_members}")
    for m, w in zip(tree_members, weights):
        log(f"  weight[{m}] = {w:.4f}  (val PR-AUC {val_pr_auc[m]:.4f})")

    ens_val = np.zeros_like(y_va, dtype=float)
    ens_test = np.zeros_like(y_te, dtype=float)
    for m, w in zip(tree_members, weights):
        ens_val += w * val_pred[m]
        ens_test += w * test_pred[m]
    val_pred["ensemble"] = ens_val
    test_pred["ensemble"] = ens_test

    # ---- TEST ONCE on 2025 ----
    log("\n" + "-" * 70)
    log("TEST (2025, touched once)")
    log("-" * 70)
    rows = []
    for name, p in test_pred.items():
        rows.append({
            "model": name,
            "is_baseline": name in BASELINE_MODELS,
            "is_ensemble": name == "ensemble",
            "test_pr_auc": float(average_precision_score(y_te, p)),
            "test_roc_auc": float(roc_auc_score(y_te, p)),
            "val_pr_auc": val_pr_auc.get(name, np.nan),
        })
    results = pd.DataFrame(rows).sort_values("test_pr_auc", ascending=False)
    for _, r in results.iterrows():
        tag = "BASE" if r.is_baseline else ("ENS " if r.is_ensemble else "    ")
        log(f"  [{tag}] {r.model:<10} PR-AUC={r.test_pr_auc:.4f}  ROC-AUC={r.test_roc_auc:.4f}")

    # ---- bootstrap CI: ensemble vs each model on PR-AUC ----
    log("\nbootstrap 95% CI on PR-AUC difference (ensemble - model):")
    boot = {}
    for name, p in test_pred.items():
        if name == "ensemble":
            continue
        b = bootstrap_pr_auc_diff(y_te, ens_test, p)
        boot[name] = b
        star = " *" if b["excludes_zero"] else ""
        log(f"  ensemble - {name:<10} = {b['point']:+.4f}  "
            f"[{b['ci_low']:+.4f}, {b['ci_high']:+.4f}]{star}")

    # ---- DeLong on paired ROC-AUC: ensemble vs each model (secondary) ----
    log("\nDeLong paired ROC-AUC test (ensemble vs model):")
    delong = {}
    for name, p in test_pred.items():
        if name == "ensemble":
            continue
        a1, a2, z, pv = delong_roc_test(y_te.astype(float), ens_test, p)
        delong[name] = {"auc_ensemble": a1, "auc_model": a2, "z": z, "p_value": pv}
        log(f"  ensemble vs {name:<10} z={z:+.3f}  p={pv:.4f}")

    result = {
        "config": config,
        "selected": selected,
        "val_pr_auc": val_pr_auc,
        "ensemble_members": tree_members,
        "ensemble_weights": dict(zip(tree_members, weights.tolist())),
        "results": results,
        "bootstrap": boot,
        "delong": delong,
        "predictions": {"val": val_pred, "test": test_pred},
        "y": {"val": y_va, "test": y_te},
        # extras for downstream experiments (E2 missingness reuses these
        # without retraining): the calibrated models, the feature order, and
        # the held-out test frame keyed for transform-and-repredict.
        "_calibrated": calibrated,
        "_feature_cols": list(feats),
        "_df_test": df_te.reset_index(drop=True),
        "_ensemble_weights_ordered": list(zip(tree_members, weights.tolist())),
    }

    if getattr(config, "autosave", False):
        save_experiment_outputs(result, config.name)

    return result


# ---------------------------------------------------------------------
# 10. Auto-saving of experiment outputs
# ---------------------------------------------------------------------
def save_experiment_outputs(result, name, out_dir=None):
    """
    Persist an experiment result to disk: a full pickle (everything) plus a
    human-readable per-model CSV. Called automatically when the config has
    autosave=True. Lightweight model objects are dropped from the pickle to
    keep it small unless keep_models=True is passed via the config.
    """
    import pickle
    from panel_config import PANEL_DIR
    out = out_dir or (PANEL_DIR / "experiment_outputs")
    out.mkdir(parents=True, exist_ok=True)

    # results CSV
    result["results"].to_csv(out / f"{name}_results.csv", index=False)

    # full pickle, minus the heavy fitted models by default
    slim = {k: v for k, v in result.items() if k != "_calibrated"}
    with open(out / f"{name}_full.pkl", "wb") as f:
        pickle.dump(slim, f)
    print(f"[autosave] wrote {out/(name+'_results.csv')} and {name}_full.pkl")
