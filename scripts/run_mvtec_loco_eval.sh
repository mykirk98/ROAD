#!/usr/bin/env bash
# Convenience wrapper to run the MVTec-LOCO-AD multiple-experiment evaluator
# Usage: ./scripts/run_mvtec_loco_eval.sh [--config PATH] [--dataset PATH] [--output PATH] [--dry_run True|False] [--workers N]

set -euo pipefail

# Default values
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="${ROOT_DIR}/mvtec_loco_ad_evaluation/experiment_configs.json"
DATASET_BASE_DIR="/home/gpuadmin/changseong/dataset/MVTEC_LOCO_AD"
OUTPUT_DIR="${ROOT_DIR}/results"
DRY_RUN="True"
WORKERS=32
NICENESS=19

# Allow overriding OMP/MKL threads to avoid oversubscription when using multiple
# python worker processes.
OMP_THREADS=1

show_help() {
  cat <<EOF
Usage: $(basename "$0") [options]

Options:
  --config PATH        Path to experiment_configs.json (default: ${CONFIG})
  --dataset PATH       Dataset base dir (default: ${DATASET_BASE_DIR})
  --output PATH        Output dir for metrics (default: ${OUTPUT_DIR})
  --dry_run True|False If 'True' prints calls, otherwise runs evaluation (default: ${DRY_RUN})
  --workers N          Number of parallel workers passed to evaluator (default: ${WORKERS})
  --niceness N         niceness for worker processes (default: ${NICENESS})
  --omp-threads N      Set OMP/MKL/OPENBLAS threads to avoid oversubscription (default: ${OMP_THREADS})
  -h, --help           Show this help message
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --config)
      CONFIG="$2"; shift 2;;
    --dataset)
      DATASET_BASE_DIR="$2"; shift 2;;
    --output)
      OUTPUT_DIR="$2"; shift 2;;
    --dry_run)
      DRY_RUN="$2"; shift 2;;
    --workers)
      WORKERS="$2"; shift 2;;
    --niceness)
      NICENESS="$2"; shift 2;;
    --omp-threads)
      OMP_THREADS="$2"; shift 2;;
    -h|--help)
      show_help; exit 0;;
    *)
      echo "Unknown argument: $1" >&2; show_help; exit 2;;
  esac
done

echo "Running MVTec-LOCO-AD multiple evaluation"
echo "  config:         $CONFIG"
echo "  dataset_base_dir:$DATASET_BASE_DIR"
echo "  output_dir:     $OUTPUT_DIR"
echo "  dry_run:        $DRY_RUN"
echo "  workers:        $WORKERS"
echo "  niceness:       $NICENESS"
echo "  omp_threads:    $OMP_THREADS"

# Try to activate conda env 'efficientad' if available (non-fatal)
if [ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]; then
  # shellcheck source=/dev/null
  . "$HOME/anaconda3/etc/profile.d/conda.sh" && conda activate efficientad || true
elif [ -f "/opt/conda/etc/profile.d/conda.sh" ]; then
  . "/opt/conda/etc/profile.d/conda.sh" && conda activate efficientad || true
fi

# Export PYTHONPATH so the evaluation script can import package modules
export PYTHONPATH="$ROOT_DIR"

# Limit OpenMP/MKL threads to avoid oversubscription
export OMP_NUM_THREADS="$OMP_THREADS"
export MKL_NUM_THREADS="$OMP_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_THREADS"
export NUMEXPR_MAX_THREADS="$OMP_THREADS"

# Build python call
CMD=(python "${ROOT_DIR}/mvtec_loco_ad_evaluation/evaluate_multiple_experiments.py"
     --experiment_configs "$CONFIG"
     --dataset_base_dir "$DATASET_BASE_DIR"
     --output_dir "$OUTPUT_DIR"
     --curve_max_distance 0.001
  --dry_run "$DRY_RUN"
  --num_parallel_workers "$WORKERS")

echo
echo "Command: ${CMD[*]}"

if [ "$DRY_RUN" = "True" ]; then
  "${CMD[@]}"
else
  nice -n "$NICENESS" "${CMD[@]}"
fi