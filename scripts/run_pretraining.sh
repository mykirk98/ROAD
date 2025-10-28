#!/usr/bin/env bash
set -euo pipefail

# Defaults
OUTPUT_FOLDER="output/pretraining/1/"
IMAGENET_TRAIN_PATH="/data/Datasets/ILSVRC2012/ILSVRC2012_img_train"
MODEL_SIZE="small"
TRAIN_STEPS=60000
BATCH_SIZE=16
GPU="2"

cd /home/gpuadmin/changseong/myEfficientAD

echo "🚀 EfficientAD pretraining — 시작: $(date)"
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

print_help() {
  cat <<'EOF'
Usage: run_pretraining.sh [options]

Options:
  --output-folder PATH     Output folder for saved models (default: output/pretraining/1/)
  --imagenet-train PATH    Path to ImageNet train images (default: /data/Datasets/ILSVRC2012/ILSVRC2012_img_train)
  --model-size SIZE        PDN model size: small or medium (default: small)
  --train-steps N          Number of training steps (default: 60000)
  --batch-size N           Batch size for training (default: 16)
  --gpu ID                 GPU id to prefer (optional)
  -h, --help               Show this help message

Example:
  ./scripts/run_pretraining.sh --output-folder output/pretraining/1 --model-size small --train-steps 60000 --batch-size 16 --gpu 0
EOF
}

# Parse args
while [[ $# -gt 0 ]]; do
  case "$1" in
    --output-folder)
      OUTPUT_FOLDER="$2"; shift 2;;
    --imagenet-train)
      IMAGENET_TRAIN_PATH="$2"; shift 2;;
    --model-size)
      MODEL_SIZE="$2"; shift 2;;
    --train-steps)
      TRAIN_STEPS="$2"; shift 2;;
    --batch-size)
      BATCH_SIZE="$2"; shift 2;;
    --gpu)
      GPU="$2"; shift 2;;
    -h|--help)
      print_help; exit 0;;
    *)
      echo "Unknown option: $1"; print_help; exit 1;;
  esac
done

# Find python
PYTHON_CMD="$(command -v python3 || command -v python)"
if [[ -z "$PYTHON_CMD" ]]; then
  echo "Python not found in PATH. Install Python 3 or adjust PATH." >&2
  exit 1
fi

# Build command
CMD=("$PYTHON_CMD" "src/pretraining.py"
  -o "$OUTPUT_FOLDER"
  --imagenet_train_path "$IMAGENET_TRAIN_PATH"
  --model_size "$MODEL_SIZE"
  --train_steps "$TRAIN_STEPS"
  --batch_size "$BATCH_SIZE"
)

if [[ -n "$GPU" ]]; then
  CMD+=(--gpu "$GPU")
fi

# Show command and run
echo "Running: ${CMD[@]}"
exec "${CMD[@]}"
