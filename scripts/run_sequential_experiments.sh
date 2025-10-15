#!/usr/bin/env bash
set -euo pipefail

# Run MVTEC_AD (15 classes) then MVTEC_LOCO_AD (5 classes) sequentially
# across a fixed set of GPUs. Each batch uses N gpus in parallel and waits
# for all to finish before starting the next batch.

cd /home/gpuadmin/changseong/myEfficientAD

# Safe conda initialization (non-fatal)
if [ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]; then
    . "$HOME/anaconda3/etc/profile.d/conda.sh"
elif [ -f "/opt/conda/etc/profile.d/conda.sh" ]; then
    . "/opt/conda/etc/profile.d/conda.sh"
elif [ -f "/home/gpuadmin/anaconda3/etc/profile.d/conda.sh" ]; then
    . "/home/gpuadmin/anaconda3/etc/profile.d/conda.sh"
fi
conda activate efficientad || true

# User-configurable variables
GPUS=(4 5 6)                # default GPU list; change as needed or pass via env
MODEL_SIZE="medium"
EXP_ID="medium"
TRAIN_STEPS=70000
DRY_RUN="False"            # set to True to only print commands

LOG_DIR="./logs"
mkdir -p "$LOG_DIR"

# MVTEC_AD 15 classes (order matters for your scheduling)
MVTEC_AD_CLASSES=(
  bottle cable capsule carpet grid
  hazelnut leather metal_nut pill screw
  tile toothbrush transistor wood zipper
)

# MVTEC_LOCO_AD 5 classes
MVTEC_LOCO_AD_CLASSES=(breakfast_box juice_bottle pushpins screw_bag splicing_connectors)

run_dataset_classes() {
  local dataset="$1"
  shift
  local -n classes_ref=$1

  local ngpus=${#GPUS[@]}
  echo "Running dataset: $dataset with ${ngpus} GPU(s): ${GPUS[*]}"

  # iterate classes in chunks of ngpus
  local total=${#classes_ref[@]}
  local i=0
  while [ $i -lt $total ]; do
    PIDS=()
    JOB_INFO=()
    for j in $(seq 0 $((ngpus-1))); do
      idx=$((i + j))
      if [ $idx -ge $total ]; then
        break
      fi
      cls=${classes_ref[$idx]}
      gpu=${GPUS[$j]}
      logfile="$LOG_DIR/efficientad_${dataset}_${cls}_gpu${gpu}_$(date +%Y%m%d_%H%M%S).log"

      cmd=(python src/efficientad.py --dataset "$dataset" --cls "$cls" --exp_id "$EXP_ID" --model_size "$MODEL_SIZE" --train_steps "$TRAIN_STEPS" --gpu "$gpu")

      echo "Starting: ${cmd[*]}  > $logfile"
      if [ "$DRY_RUN" = "True" ]; then
        echo "DRY_RUN: ${cmd[*]} > $logfile"
      else
        "${cmd[@]}" >"$logfile" 2>&1 &
        PIDS+=($!)
        JOB_INFO+=("$cls:$gpu:$logfile")
      fi
    done

    # If we started jobs, wait for them
    if [ ${#PIDS[@]} -gt 0 ]; then
      echo "Launched ${#PIDS[@]} job(s):"
      for info in "${JOB_INFO[@]}"; do
        IFS=':' read -r jc jg jlog <<< "$info"
        echo "  - class=$jc gpu=$jg log=$jlog"
      done

      # wait for all
      for pid in "${PIDS[@]}"; do
        if kill -0 "$pid" 2>/dev/null; then
          wait "$pid"
          rc=$?
          echo "Process $pid exited with $rc"
        else
          echo "Process $pid not found (may have exited quickly)"
        fi
      done
    fi

    # advance to next chunk
    i=$((i + ngpus))
    echo "Batch completed. Moving to next batch (if any)."
    sleep 2
  done
}

echo "=== START: Sequential experiments $(date) ==="

# 1) run MVTEC_AD (use dataset identifier exactly as efficientad expects)
run_dataset_classes "MVTEC_AD" MVTEC_AD_CLASSES

# 2) run MVTEC_LOCO_AD
run_dataset_classes "MVTEC_LOCO_AD" MVTEC_LOCO_AD_CLASSES

echo "=== ALL DONE: $(date) ==="
