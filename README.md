# Fire-risk: weekly fire-occurrence risk modelling for Dubai

A reproducible pipeline that predicts **weekly fire occurrence** across the 219
analysis areas of Dubai. It builds a spatio-temporal feature panel from several open
data sources, trains a precision-recall-weighted ensemble of four tree models
(random forest, gradient boosting, XGBoost, LightGBM) against a logistic-regression
baseline, and runs three experiments: feature completeness, robustness to missing
sources, and training-window length. The resulting figures and tables form Chapter 4
of the dissertation.

The panel is a fixed grid of **219 areas × 313 weeks = 68,547 area-week rows**
(2020–2025), with a positive rate of ≈ 2.7 %.

---

## Data and outputs (not in this repository)

This repository holds code only. The raw inputs and generated artifacts are shared
separately (link provided alongside the repository), since the largest data file is
over GitHub's size limit. The share has three folders that mirror this layout:

- **`data/`** — raw inputs (`datasets/`, `geojson/`, `lookup/`).
- **`panel/`** — generated matrices and `experiment_outputs/`.
- **`figures/`** — the rendered Chapter 4 figures.

To run the pipeline, drop `data/`, `panel/`, and `figures/` into the repository root
next to `src/`.

---

## Quickstart

```bash
# environment (conda recommended; or pip install -r requirements.txt on Python 3.11)
conda env create -f environment.yml
conda activate fire-risk
pip install papermill

# run the whole pipeline: features -> target -> models -> figures
./run_pipeline.sh
```

Results land in `panel/` and `figures/`. The modelling stage is an exhaustive grid
search and takes **hours** — run it on a machine you can leave alone.

Useful flags:

```bash
./run_pipeline.sh --with-qa            # also run the optional QA notebooks
./run_pipeline.sh --from=04_modelling  # skip straight to the experiments
```

Requires **Python 3.11** and `scikit-learn >= 1.6`; the full dependency list is in
`environment.yml` / `requirements.txt`. No GPU or network access needed.

---

## What the pipeline does

| Stage | What it does | Key output |
|------|---------------|------------|
| **02_features** | Aggregates each source (population, weather, DLD sales, rent, traffic, POI) to community×week and joins them | `panel/auxiliary_feature_matrix.parquet` |
| **03_target** | Builds the fire target and the lagged fire-history feature, then assembles the modelling matrix | `panel/modelling_matrix.parquet` |
| **04_modelling** | E1 feature completeness, E2 missingness robustness, E3 training-window length | `panel/experiment_outputs/` |
| **05_figures** | Renders the 16 Chapter 4 figures from the experiment outputs | `figures/*.png` |

Stages 00–01 (fire-record cleaning and the geometry bridge) were already run; their
outputs are in the shared `data/` and `panel/` folders, so the run starts at stage 02.
Stage 05 rebuilds all figures from saved artifacts in seconds, with no retraining.

---

## Notes

- A fixed seed (42) is used throughout. Tree ensembles are mildly non-deterministic
  across platforms, so metrics can vary by ~0.001–0.002 PR-AUC between machines; pin
  the versions in `environment.yml` for a tighter match.
- `src/05_figures/README.md` documents how to regenerate individual figures.
