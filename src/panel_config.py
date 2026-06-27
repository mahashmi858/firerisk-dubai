"""
panel_config.py
Shared configuration and helpers for the staged feature-assembly pipeline.
Import at the top of every aggregation notebook and the final assembler:
    from panel_config import *

All locked design decisions live here so the staged notebooks cannot drift.
"""
from pathlib import Path
import os
import pandas as pd

# ------------------------------------------------------------------
# 1. ROOT PATHS  (portable: defaults to the repo root, override with FIRE_RISK_ROOT)
# ------------------------------------------------------------------
ROOT = Path(os.environ.get("FIRE_RISK_ROOT", Path(__file__).resolve().parent.parent))

# Source files (all in the dataset folder)
DATA = ROOT / "data" / "datasets"
PATH_POPULATION = DATA / "population.csv"
PATH_WEATHER    = DATA / "dubai_daily_weather_2020_2025.csv"
PATH_DLD_SALES  = DATA / "dld_residential_sales_2020_2025.parquet"
PATH_RENT       = DATA / "rent_residential_contracts_2020_2025.parquet"
PATH_TRAFFIC    = DATA / "traffic_incidents_2020_2025_spatial_ready.parquet"
PATH_POI        = DATA / "osm_dubai_selected_features_point_ready.parquet"

# Spine / reference inputs
PATH_SKELETON     = ROOT / "panel" / "modelling_panel_skeleton.csv"
PATH_AREA_MASTER  = ROOT / "panel" / "active_analysis_area_master.csv"
PATH_GEOJSON      = ROOT / "data" / "geojson" / "active_analysis_area_geometries.geojson"           # analysis-area polygons (figures/choropleths; keyed by analysis_area_code)
PATH_COMMUNITY_GEOJSON = ROOT / "data" / "geojson" / "Community_Divisions_in_Dubai_Municipality_DEMO.geojson"  # raw DM community polygons (has COMM_NUM; used by spatial aggregations)
PATH_DLD_LOOKUP   = ROOT / "data" / "lookup" / "lkp_areas_2026-04-29_14-03-23_1.xlsx"

# Tier A inputs (fire side)
PATH_FIRE_V3      = DATA / "fire_Dataset_SystemB_final_v3.xlsx"
PATH_KEY          = ROOT / "data" / "lookup" / "system_b_manual_lookup_key.xlsx"

# Staged aggregated outputs (all parquet)
STAGE_DIR = ROOT / "panel" / "feature_stage"
STAGE_DIR.mkdir(parents=True, exist_ok=True)
OUT_POPULATION = STAGE_DIR / "agg_population_community_week.parquet"
OUT_WEATHER    = STAGE_DIR / "agg_weather_week.parquet"
OUT_DLD_SALES  = STAGE_DIR / "agg_dld_sales_community_week.parquet"
OUT_RENT       = STAGE_DIR / "agg_rent_community_week.parquet"
OUT_TRAFFIC    = STAGE_DIR / "agg_traffic_community_week.parquet"
OUT_POI        = STAGE_DIR / "agg_poi_community_static.parquet"

# Final modelling matrix
PANEL_DIR = ROOT / "panel"
OUT_MATRIX_RAW     = PANEL_DIR / "modelling_matrix_raw.parquet"
OUT_MATRIX_AUDITED = PANEL_DIR / "modelling_matrix_audited.parquet"
OUT_MATRIX         = PANEL_DIR / "modelling_matrix.parquet"   # final name UNCHANGED

# ------------------------------------------------------------------
# 2. CRS CONSTANTS
# ------------------------------------------------------------------
CRS_GEOGRAPHIC = "EPSG:4326"   # lon/lat
CRS_PROJECTED  = "EPSG:32640"  # UTM 40N, for joins / representative points


SEED            = 42
ORIGIN          = pd.Timestamp("2020-01-01")
VAL_WEEK_START  = 209   # 2024-01-03
TEST_WEEK_START = 261   # 2025-01-01
# resolve to week_index boundaries from the calendar, not literals:
# TEST_WEEK_START = first week_index where week_start.year == 2025
# VAL_WEEK_START  = first week_index where week_start.year == 2024

# ------------------------------------------------------------------
# 3. LOCKED LAG RULES (A3 Table 2 + locked feature-construction spec)
# ------------------------------------------------------------------
LAG_POPULATION_YEARS   = 1   # use year T-1 for year T
LAG_DLD_MONTHS         = 1   # month T-1 for any week in month T
LAG_RENT_MONTHS        = 1   # month T-1
LAG_TRAFFIC_MONTHS     = 1   # "last completed period" pinned to prior month
FIRE_HISTORY_WEEKS     = 4   # rolling prior-N-week fire count, current week EXCLUDED
WEATHER_SAME_WEEK      = True  # observed environmental context, no lag
POI_STATIC             = True  # no temporal lag

# ------------------------------------------------------------------
# 4. COMMUNITY -> ANALYSIS-AREA RESOLVER
# ------------------------------------------------------------------
def load_community_to_area(path_area_master=PATH_AREA_MASTER):
    """
    Returns a long DataFrame: one row per (community_code, analysis_area_code).
    Official communities map 1:1. Custom dissolved areas expand their
    semicolon component lists so each component community routes to the custom area.
    """
    m = pd.read_csv(path_area_master)
    rows = []
    for _, r in m.iterrows():
        area = r["analysis_area_code"]
        if r["analysis_area_type"] == "official_community":
            rows.append((int(r["community_code"]), area))
        else:  # custom_dissolved_area
            for code in str(r["component_community_codes"]).split(";"):
                code = code.strip()
                if code:
                    rows.append((int(float(code)), area))
    out = pd.DataFrame(rows, columns=["community_code", "analysis_area_code"]).drop_duplicates()
    return out

# ------------------------------------------------------------------
# 5. WEEK CALENDAR (FIXED SPINE, Cui-style forward tiling)
# ------------------------------------------------------------------
# Following Cui et al. (2024) Section 2.2.1: fixed 7-day windows tiled
# forward from the study-period ORIGIN, each interval identified by its
# first day. NOT aligned to ISO calendar weekdays, since weekday alignment
# carries no predictive relevance for fire occurrence.
#
# week_index 0 starts at WEEK_CALENDAR_START (2020-01-01). Tiling continues
# in 7-day steps up to and INCLUDING the week that contains the last fire
# record. This yields 313 weeks ending 2025-12-30, capturing every fire
# with no pre-2020 spillover and no empty trailing week.
WEEK_CALENDAR_START    = pd.Timestamp("2020-01-01")  # study-period origin
WEEK_CALENDAR_LASTFIRE = pd.Timestamp("2025-12-26")  # last in-scope fire record (System B v3)


# =====================================================================
# 6. MODELLING CONFIG  (append to panel_config.py)
# ---------------------------------------------------------------------
# Locked here so the harness and all three experiments cannot drift.
# Seed, ORIGIN, VAL_WEEK_START, TEST_WEEK_START already defined above.
# =====================================================================

# ---- Cross-validation (model selection within the TRAIN region only) ----
N_CV_FOLDS  = 5            # expanding-window forward-chaining folds, weeks 0..208
CV_SCHEME   = "expanding"  # expanding window (train grows); not sliding
# Rationale (see cv_methodology_decision_note): blocked/forward-chaining CV
# per Bergmeir & Benitez (2012); five folds keeps every fold above the
# rare-event positive floor for PR-AUC stability. Fold count is disclosed,
# not cited.

# ---- Train / val / test boundaries (already locked above) ----
# train weeks  : 0 .. VAL_WEEK_START-1            (0..208)
# val   weeks  : VAL_WEEK_START .. TEST_WEEK_START-1   (209..260, year 2024)
# test  weeks  : TEST_WEEK_START .. last              (261..312, year 2025)
TRAIN_WEEK_END_EXCL = VAL_WEEK_START   # 209  (train is [0, 209))

# ---- Evaluation ----
N_BOOTSTRAP   = 1000       # bootstrap resamples for 95% CIs on PR-AUC diffs
CI_ALPHA      = 0.05       # 95% two-sided
HEADLINE_METRIC = "pr_auc" # rare-event headline; ROC-AUC secondary

# ---- Keys / targets (names as they appear in modelling_matrix.parquet) ----
KEY_COLS      = ["analysis_area_code", "week_index"]
TARGET_BINARY = "fire_occurrence"
TARGET_COUNT  = "fire_count"
FIRE_HISTORY_COL = "aux_fire_history_4w"   # the one Jin-premise deviation feature

# ---- Model roster ----
# Ensemble = the four tree models (faithful to Cui's membership). LR is a
# standalone baseline, reported but NOT an ensemble member. The only
# ensemble deviation from Cui is PR-AUC weighting replacing R^2 weighting.
ENSEMBLE_MODELS = ["rf", "gbdt", "xgb", "lgbm"]
BASELINE_MODELS = ["lr"]
ALL_MODELS      = BASELINE_MODELS + ENSEMBLE_MODELS

# ---- Locked hyperparameter search spaces (handover Section 2) ----
# Grid search WITHIN the CV folds. Class imbalance handled by inverse-frequency
# weighting (class_weight='balanced' for sklearn models / scale_pos_weight for
# boosting), applied in the harness, not encoded as a tuned hyperparameter.
SEARCH_SPACES = {
    "rf": {
        "n_estimators":     [200, 500, 1000],
        "max_depth":        [None, 10, 20],
        "min_samples_leaf": [1, 5, 10],
    },                                            # 27 combos
    "gbdt": {
        "learning_rate":    [0.01, 0.05, 0.1],
        "max_depth":        [3, 5, 7],
        "n_estimators":     [100, 300, 500],
    },                                            # 27 combos
    "xgb": {
        "learning_rate":    [0.01, 0.05, 0.1],
        "max_depth":        [3, 5, 7],
        "n_estimators":     [100, 300, 500],
        "reg_lambda":       [0, 1, 10],
    },                                            # 270 combos (scale_pos_weight set in harness)
    "lgbm": {
        "learning_rate":    [0.01, 0.05, 0.1],
        "max_depth":        [3, 5, 7],
        "n_estimators":     [100, 300, 500],
        "num_leaves":       [31, 63, 127],
    },                                            # 81 combos
}
# LR baseline is not grid-searched (single sensible configuration); it exists
# to answer "does tree complexity beat a linear model", not to be tuned.
LR_CONFIG = {"C": 1.0, "max_iter": 2000, "solver": "lbfgs"}



def build_week_calendar(start=WEEK_CALENDAR_START, last_event=WEEK_CALENDAR_LASTFIRE):
    """
    Cui-style forward-tiled 7-day week calendar from the study origin.
    Columns: week_index, week_start, week_end (inclusive day 7),
             week_end_exclusive (next window start). Datetimes.
    Tiling stops at the week CONTAINING last_event (inclusive), so the panel
    spans the data without padding empty trailing weeks.
    """
    rows = []
    i = 0
    ws = start
    while True:
        wee = ws + pd.Timedelta(days=7)
        rows.append((i, ws, ws + pd.Timedelta(days=6), wee))
        if ws <= last_event < wee:
            break
        i += 1
        ws = wee
    wk = pd.DataFrame(rows, columns=["week_index", "week_start", "week_end", "week_end_exclusive"])
    return wk

def month_to_week_map(wk=None):
    """
    Maps each (year, month) to the week_indices whose week_start falls in it.
    Used to apply month T-1 lag rules (DLD, rent, traffic) onto the week grid:
    a week in month M receives the aggregated value of month M-1.
    """
    if wk is None:
        wk = build_week_calendar()
    wk = wk.copy()
    wk["year"] = wk["week_start"].dt.year
    wk["month"] = wk["week_start"].dt.month
    return wk[["week_index", "week_start", "year", "month"]]