#!/usr/bin/env bash
set -euo pipefail

# Run MVTEC_AD (15 classes) then MVTEC_LOCO_AD (5 classes) sequentially
# across a fixed set of GPUs. Each batch uses N gpus in parallel and waits
# for all to finish before starting the next batch.

cd /home/gpuadmin/changseong/myEfficientAD

echo "🚀 EfficientAD Sequential Run — 시작: $(date)"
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

# User-configurable variables
GPUS=(7 7 7 6 6 6 5 5 5 4 4 4 3 3 3)               # default GPU list; change as needed or pass via env
MODEL_SIZE="small" # 'small', 'medium', '3x3rf27', '3x3rf31', '3x3rf39', '3x3rf51', '3x3rf59', 'deep7rf33', 'deep8rf33', 'mix'
EXP_ID="small/AE-original"
AUTOENCODER="original"  # 'original', '6down6up', 'transpose'
IMAGENET="/data/Datasets/ILSVRC2012/ILSVRC2012_img_train"   # path to ImageNet train images
TRAIN_STEPS=70000
DRY_RUN="False"            # set to True to only print commands

LOG_DIR="./logs"
mkdir -p "$LOG_DIR"

# MVTEC_AD 15 classes (order matters for your scheduling)
MVTEC_AD_CLASSES=(bottle cable capsule carpet grid hazelnut leather metal_nut pill screw tile toothbrush transistor wood zipper)

# MVTEC_LOCO_AD 5 classes
MVTEC_LOCO_AD_CLASSES=(breakfast_box juice_bottle pushpins screw_bag splicing_connectors)

run_dataset_classes() {
  local dataset="$1"
  shift
  local -n classes_ref=$1

  local ngpus=${#GPUS[@]}
  echo "📋 실행 데이터셋: $dataset"
  echo "   - GPU 수: ${ngpus} (목록: ${GPUS[*]})"
  echo "   - 총 클래스 수: ${#classes_ref[@]}"
  echo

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

      cmd=(python src/efficientad.py --dataset "$dataset" --cls "$cls" --exp_id "$EXP_ID" --model_size "$MODEL_SIZE" --ae_type "$AUTOENCODER" --imagenet_train_path "$IMAGENET" --train_steps "$TRAIN_STEPS" --gpu "$gpu")

      echo "🔧 시작: ${cmd[*]}  > $logfile"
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
      echo "🎯 시작된 작업 수: ${#PIDS[@]}"
      for info in "${JOB_INFO[@]}"; do
        IFS=':' read -r jc jg jlog <<< "$info"
        echo "  - 클래스: $jc | GPU: $jg | 로그: $jlog"
      done

      # wait for all
      for pid in "${PIDS[@]}"; do
        if kill -0 "$pid" 2>/dev/null; then
          wait "$pid"
          rc=$?
          if [ $rc -eq 0 ]; then
            echo "   ✅ PID $pid 종료 성공 (코드: $rc)"
          else
            echo "   ❌ PID $pid 비정상 종료 (코드: $rc)"
            echo "      # 로그 확인:"
            # find matching job_info for this pid
            # (best effort: print last job log)
            echo "      tail -n 20 \"${jlog:-$LOG_DIR/UNKNOWN}\""
          fi
        else
          echo "   ⚠️ PID $pid를 찾을 수 없음 (이미 종료됐을 수 있음)"
        fi
      done
    fi

    # advance to next chunk
    i=$((i + ngpus))
    echo "✅ 배치 완료. 다음 배치로 이동합니다 (있으면)."
    sleep 2
  done
}

echo "=== START: Sequential experiments $(date) ==="

# 1) run MVTEC_AD (use dataset identifier exactly as efficientad expects)
# run_dataset_classes "MVTEC_AD" MVTEC_AD_CLASSES

# 2) run MVTEC_LOCO_AD
run_dataset_classes "MVTEC_LOCO_AD" MVTEC_LOCO_AD_CLASSES

echo "=== ALL DONE: $(date) ==="
