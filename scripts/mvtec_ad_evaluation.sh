#!/usr/bin/env bash

cd /home/gpuadmin/changseong/myEfficientAD/mvtec_ad_evaluation

echo "🚀 EfficientAD MVTec AD Evaluation — 시작: $(date)"
echo

# Safe conda initialization (non-fatal)
if [ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]; then
    . "$HOME/anaconda3/etc/profile.d/conda.sh"
elif [ -f "/opt/conda/etc/profile.d/conda.sh" ]; then
    . "/opt/conda/etc/profile.d/conda.sh"
elif [ -f "/home/gpuadmin/anaconda3/etc/profile.d/conda.sh" ]; then
    . "/home/gpuadmin/anaconda3/etc/profile.d/conda.sh"
fi
conda activate efficientad || true

# mvtec_ad_evaluation/evaluate_multiple_experiments.py 파일을 실행할 수 있도록 쉘스크립트 작성하기
# 기본값
# CONFIG="/home/gpuadmin/changseong/myEfficientAD/mvtec_ad_evaluation/experiment_configs.json"
CONFIG="/home/gpuadmin/changseong/myEfficientAD/scripts/mvtec_ad_experiment_configs.json"
DATASET_BASE_DIR="/home/gpuadmin/changseong/dataset/MVTEC_AD"
OUTPUT_DIR="/home/gpuadmin/changseong/myEfficientAD/metrics"
DRY_RUN="False"
PRO_LIMIT=0.3

show_help() {
    cat <<EOF
Usage: $(basename "$0") [options]

Options:
  --config PATH      Path to experiment_configs.json (default: ${CONFIG})
  --dataset PATH     Dataset base dir (default: ${DATASET_BASE_DIR})
  --output PATH      Output dir for metrics (default: ${OUTPUT_DIR})
  --dry_run True|False  If True, only print calls (default: ${DRY_RUN})
  --pro_limit FLOAT  PRO integration limit (default: ${PRO_LIMIT})
  -h, --help         Show this help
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
        --pro_limit)
            PRO_LIMIT="$2"; shift 2;;
        -h|--help)
            show_help; exit 0;;
        *)
            echo "Unknown arg: $1" >&2; show_help; exit 2;;
    esac
done

echo "Config: $CONFIG"
echo "Dataset base dir: $DATASET_BASE_DIR"
echo "Output dir: $OUTPUT_DIR"
echo "Dry run: $DRY_RUN"
echo "PRO limit: $PRO_LIMIT"

# Build python call
CMD=(python "${PWD}/evaluate_multiple_experiments.py"
     --experiment_configs "$CONFIG"
     --dataset_base_dir "$DATASET_BASE_DIR"
     --output_dir "$OUTPUT_DIR"
     --dry_run "$DRY_RUN"
     --pro_integration_limit "$PRO_LIMIT")

echo
echo "Command: ${CMD[*]}"

if [ "$DRY_RUN" = "True" ]; then
    "${CMD[@]}"
else
    "${CMD[@]}"
fi

# After running evaluations, optionally print aggregated metrics using print_metrics.py
# Use the metrics folder (OUTPUT_DIR). If OUTPUT_DIR contains multiple experiment subfolders,
# print_metrics.py will summarize them. Honor DRY_RUN by printing the command instead of executing.
PRINT_CMD=(python "${PWD}/print_metrics.py" --metrics_folder "$OUTPUT_DIR")

echo
echo "Print metrics command: ${PRINT_CMD[*]}"

if [ "$DRY_RUN" = "True" ]; then
    "${PRINT_CMD[@]}"
else
    "${PRINT_CMD[@]}"
fi
