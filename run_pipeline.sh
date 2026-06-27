#!/usr/bin/env bash
# Reproduce the pipeline end-to-end, streaming live progress to the terminal.
# Starts from data/datasets/fire_Dataset_SystemB_final_v3.xlsx, ends at figures/.
# Stages 00 (System B cleaning) and 01 (panel skeleton) are already-run upstream.
#
#   conda activate fire-risk
#   pip install papermill                  # one-time, if not already installed
#   ./run_pipeline.sh                      # full chain, stages 02 -> 05
#   ./run_pipeline.sh --with-qa            # also run the optional Tier-B QA notebooks
#   ./run_pipeline.sh --from=04_modelling  # skip ahead (e.g. straight to experiments)
set -euo pipefail
set -o pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="$REPO/src:${PYTHONPATH:-}"
START_TS=$(date +%s)
CUR_NB=""

# On exit (success OR failure), write a status file and ping a desktop notification,
# so an unattended overnight run tells you at a glance whether it finished.
finish() {
  rc=$?
  elapsed=$(( $(date +%s) - START_TS ))
  hms=$(printf '%dh%02dm%02ds' $((elapsed/3600)) $(((elapsed%3600)/60)) $((elapsed%60)))
  if [[ $rc -eq 0 ]]; then status="COMPLETED OK"; else status="FAILED at ${CUR_NB:-?} (exit $rc)"; fi
  {
    echo "fire-risk pipeline: $status"
    echo "finished: $(date)"
    echo "elapsed : $hms"
    echo "figures : $REPO/figures/"
  } > "$REPO/RUN_STATUS.txt"
  printf '\n\033[1m══════════════════════════════════════════════\n %s   (%s)\n══════════════════════════════════════════════\033[0m\n' "$status" "$hms"
  command -v osascript >/dev/null 2>&1 && \
    osascript -e "display notification \"$status ($hms)\" with title \"fire-risk pipeline\"" >/dev/null 2>&1 || true
}
trap finish EXIT

WITH_QA=0
FROM=""
for arg in "$@"; do
  case "$arg" in
    --with-qa)  WITH_QA=1 ;;
    --from=*)   FROM="${arg#--from=}" ;;
    *) echo "unknown argument: $arg" >&2; exit 2 ;;
  esac
done

NB=(
  02_features/agg_population.ipynb
  02_features/agg_weather.ipynb
  02_features/agg_dld_sales.ipynb
  02_features/agg_rent.ipynb
  02_features/agg_traffic.ipynb
  02_features/agg_poi.ipynb
  02_features/assemble_tier_b.ipynb
)
if [[ $WITH_QA -eq 1 ]]; then
  NB+=( 02_features/audit_tier_b.ipynb 02_features/tier_b_stats_report.ipynb 02_features/inspect_tier_b_maps.ipynb )
fi
NB+=(
  03_target/tierA_1_skeleton_build.ipynb
  03_target/tierA_2_fire_history.ipynb
  03_target/tierAB_3_assemble_matrix.ipynb
  03_target/tierAB_4_final_audit.ipynb
  03_target/tierAB_5_zerofill_structural_absence.ipynb
  04_modelling/experiment_1_feature_completeness.ipynb
  04_modelling/experiment_2_missingness.ipynb
  04_modelling/experiment_3_window.ipynb
  05_figures/chapter4_figures.ipynb
)

NOISE='Kernel is running over TCP without encryption'

# honour --from: skip notebooks until the first whose path contains the substring
started=1; [[ -n "$FROM" ]] && started=0

total=${#NB[@]}
for i in "${!NB[@]}"; do
  nb="${NB[$i]}"
  if [[ $started -eq 0 ]]; then
    [[ "$nb" == *"$FROM"* ]] && started=1 || continue
  fi
  CUR_NB="$nb"
  printf '\n\033[1m── [%d/%d] %s  (%s) ──\033[0m\n' "$((i+1))" "$total" "$nb" "$(date +%H:%M:%S)"
  nbdir="$REPO/src/$(dirname "$nb")"
  # --cwd: run in the notebook's folder so sibling-module imports resolve
  # --log-output: stream each cell's output live   --no-progress-bar: keep papermill quiet, show the harness bar
  python -u -m papermill --no-progress-bar --log-output -k python3 --cwd "$nbdir" \
    "$REPO/src/$nb" "$REPO/src/$nb" 2>&1 | { grep --line-buffered -Ev "$NOISE" || true; }
done
