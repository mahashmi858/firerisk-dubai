# Chapter 4 figures — how to regenerate

`chapter4_figures.py` rebuilds all 16 Chapter-4 figures **from saved experiment
artifacts only** — no model retraining. To produce the final dissertation figures:

1. Put the original experiment-run artifacts in `../../panel/experiment_outputs/`
   (the full list is below — **copy the CSVs and the geojson too, not just the pkls**).
2. Open `chapter4_figures.ipynb` in this folder and **Run All**. It reads the
   artifacts and writes the 16 PNGs into `panel/experiment_outputs/figures/`.
   This takes seconds, not the 14-hour modelling run.
3. Copy the PNGs you want into the repo-level `figures/` folder (the deliverables).

Each figure **skips with a printed `[skip] … not found`** if its input is missing,
rather than crashing — so a missing artifact silently drops a figure. Check the
notebook output for `[skip]` lines.

## Read this before copying from the Windows run

The pickles are **not** self-sufficient. The SHAP figures and the synthesis figure
read CSVs that `experiment_1` writes separately:

- `E1_shap_source_importance.csv`  → Figure 4.5 **and** half of Figure 4.12
- `E1_shap_feature_importance.csv` → Figure 4.6

If you copy only the `.pkl` files, **Figures 4.5, 4.6, and part of 4.12 will be
blank**. Bring every file in the table below.

## What each figure needs

| Doc | PNG (filename) | Function | Reads |
|-----|----------------|----------|-------|
| 4.1 | `E1_ensemble_vs_members.png` | `fig_e1_ensemble_vs_members` | `E1_results_full.pkl` |
| 4.2 | `PR_curves_E1_full_jin.png` | `fig_pr_curves` | `E1_results_full.pkl` |
| 4.3 | `ROC_curves_E1_full_jin.png` | `fig_roc_curves` | `E1_results_full.pkl` |
| 4.4 | `E1_ablation_ranking.png` | `fig_e1_ablation_ranking` | `E1_summary.csv` |
| 4.5 | `E1_shap_source.png` | `fig_e1_shap_source` | `E1_shap_source_importance.csv` |
| 4.6 | `E1_shap_top_features.png` | `fig_e1_shap_top_features` | `E1_shap_feature_importance.csv` |
| 4.7 | `E2_ablation_retained.png` | `fig_e2_ablation` | `E2_ablation.csv` |
| 4.8 | `E2_degradation.png` | `fig_e2_degradation` | `E2_degradation_curve.csv` |
| 4.9 | `E2_indicator_vs_dropout.png` | `fig_e2_indicator_vs_dropout` | `E2_indicator_vs_dropout.csv` |
| 4.10 | `E3_window_curve.png` | `fig_e3_window_curve` | `E3_window_summary.csv` |
| 4.11 | `E3_pr_curves_by_window.png` | `fig_e3_pr_curves_by_window` | `E3_window_52w_full.pkl`, `E3_window_104w_full.pkl`, `E3_window_209w_full.pkl` |
| 4.12 | `synthesis_source_agreement.png` | `fig_synthesis_source_agreement` | `E1_shap_source_importance.csv` + `E2_ablation.csv` |
| 4.13 | `spatial_choropleth.png` | `fig_spatial_choropleth` | `E2_train_full_full.pkl` + `data/geojson/active_analysis_area_geometries.geojson` |
| 4.14 | `calibration_E1_full_jin.png` | `fig_calibration` | `E1_results_full.pkl` |
| 4.15 | `threshold_E1_full_jin.png` | `fig_threshold_analysis` | `E1_results_full.pkl` |
| 4.16 | `score_dist_E1_full_jin.png` | `fig_score_distribution` | `E1_results_full.pkl` |

### Complete artifact checklist (copy all of these)

CSVs: `E1_summary.csv`, `E1_shap_source_importance.csv`, `E1_shap_feature_importance.csv`,
`E2_ablation.csv`, `E2_degradation_curve.csv`, `E2_indicator_vs_dropout.csv`, `E3_window_summary.csv`

PKLs: `E1_results_full.pkl`, `E2_train_full_full.pkl`, `E3_window_52w_full.pkl`,
`E3_window_104w_full.pkl`, `E3_window_209w_full.pkl`

Geometry (for the choropleth): `data/geojson/active_analysis_area_geometries.geojson`

## Naming note

The PNG **filenames** keep the `_full_jin` suffix — that is only an internal
identifier for the full feature set, and the doc already references those names.
The **visible** text uses your chapter's wording: titles say "full feature set",
and Figure 4.4 uses readable arm names ("Full set", "Cui-faithful (no fire history)",
"− points-of-interest", …) rather than the raw codes (`full_jin`, `no_poi`, …).
