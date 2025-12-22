#!/usr/bin/env bash

cd /home/gpuadmin/changseong/mvtec_loco_ad_evaluation

echo "🚀 EfficientAD MVTec LOCO AD Evaluation — 시작: $(date)"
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

# 실험결과를 평가할지 여부와 메트릭 출력 여부 설정
EVAL="False"
PRINT_METRICS="True"

# mvtec_loco_ad_evaluation/evaluate_multiple_experiments.py 파일을 실행할 수 있도록 쉘스크립트 작성하기
# 기본값
CONFIG="/home/gpuadmin/changseong/myEfficientAD/scripts/loco_eval.json"
DATASET_BASE_DIR="/home/gpuadmin/changseong/dataset/MVTEC_LOCO_AD"
# OUTPUT_DIR="/home/gpuadmin/changseong/myEfficientAD/metrics/MVTEC_LOCO_AD"
OUTPUT_DIR="/home/gpuadmin/changseong/myEfficientAD/metrics/MVTEC_LOCO_AD/3x3rf59"
# METRIC_TYPE="classification"  # "localization" 또는 "classification"
METRIC_TYPE="localization"  # "localization" 또는 "classification"
DRY_RUN="False"

show_help() {
    cat <<EOF
Usage: $(basename "$0") [options]

Options:
  --config PATH      Path to experiment_configs.json (default: ${CONFIG})
  --dataset PATH     Dataset base dir (default: ${DATASET_BASE_DIR})
  --output PATH      Output dir for metrics (default: ${OUTPUT_DIR})
  --metric_type      Metric type (default: ${METRIC_TYPE})
  --dry_run True|False  If True, only print calls (default: ${DRY_RUN})
  --eval True|False   If True, run evaluate_multiple_experiments.py (default: ${EVAL})
  --print_metrics True|False  If True, run print_metrics.py after evaluation (default: ${PRINT_METRICS})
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
        --metric_type)
            METRIC_TYPE="$2"; shift 2;;
        --dry_run)
            DRY_RUN="$2"; shift 2;;
        --eval)
            EVAL="$2"; shift 2;;
        --print_metrics)
            PRINT_METRICS="$2"; shift 2;;
        -h|--help)
            show_help; exit 0;;
        *)
            echo "Unknown arg: $1" >&2; show_help; exit 2;;
    esac
done

echo "Config: $CONFIG"
echo "Dataset base dir: $DATASET_BASE_DIR"
echo "Output dir: $OUTPUT_DIR"
echo "Metric type: $METRIC_TYPE"
echo "Dry run: $DRY_RUN"

# Build python call
CMD=(python "evaluate_multiple_experiments.py"
     --experiment_configs "$CONFIG"
     --dataset_base_dir "$DATASET_BASE_DIR"
     --output_dir "$OUTPUT_DIR"
     --dry_run "$DRY_RUN")

echo
echo "Command: ${CMD[*]}"

if [ "$EVAL" = "True" ]; then
    if [ "$DRY_RUN" = "True" ]; then
        echo "DRY RUN - would execute: ${CMD[*]}"
    else
        "${CMD[@]}"
    fi
else
    echo "Skipping evaluation (EVAL=False)." 
fi

# After running evaluations, optionally print aggregated metrics using print_metrics.py
# Use the metrics folder (OUTPUT_DIR). If OUTPUT_DIR contains multiple experiment subfolders,
# print_metrics.py will summarize them. Honor DRY_RUN by printing the command instead of executing.
PRINT_CMD=(python "print_metrics.py" --metrics_folder "$OUTPUT_DIR" --metric_type "$METRIC_TYPE")

echo
echo "Print metrics command: ${PRINT_CMD[*]}"

if [ "$PRINT_METRICS" = "True" ]; then
    if [ "$DRY_RUN" = "True" ]; then
        echo "DRY RUN - would execute: ${PRINT_CMD[*]}"
    else
        "${PRINT_CMD[@]}"
    fi
else
    echo "Skipping print metrics (PRINT_METRICS=False)."
fi
