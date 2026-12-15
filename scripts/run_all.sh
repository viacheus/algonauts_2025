#!/usr/bin/env bash
# Run the full replication pipeline. Extra arguments are passed to every step, e.g.
#   bash scripts/run_all.sh                       # published settings ("code" variant)
#   bash scripts/run_all.sh --variant paper       # settings as written in the Methods
#   bash scripts/run_all.sh --data-dir /path/to/algonauts_2025.competitors
set -euo pipefail
cd "$(dirname "$0")"

for step in \
    01_fc_strength 02_ridge_predictions 03_ablation 04_broken_stick 05_core_maps \
    06_retrain_core 07_modality_models 08_modality_cores 09_psts_overlap 10_atlas_tables \
    11_hrf_sweep 12_median_mask; do
  echo "=================== ${step} ==================="
  python -u "${step}.py" "$@"
done
