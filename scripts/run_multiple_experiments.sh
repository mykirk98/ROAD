#!/bin/bash

# EfficientAD 다중 실험 병렬 실행 스크립트
# 여러 객체 클래스에 대해 각각 다른 GPU에서 동시 훈련

echo "🚀 EfficientAD 다중 실험을 시작합니다..."
echo "📅 시작 시간: $(date)"
echo

# 작업 디렉토리 확인
cd /home/gpuadmin/changseong/myEfficientAD

# Python 환경 활성화 (필요한 경우 주석 해제)
# conda activate efficientad

# 로그 디렉토리 생성
LOG_DIR="./logs"
mkdir -p $LOG_DIR

# 실험 설정
# DATASET="/home/gpuadmin/changseong/dataset/MVTEC_AD"
DATASET="/home/gpuadmin/changseong/dataset/MVTEC_LOCO_AD"
# 각 객체 클래스와 할당된 GPU 목록
# ALL_MVTEC_AD_CLASSES=("bottle" "cable" "capsule" "carpet" "grid" "hazelnut" "leather" "metal_nut" "pill" "screw" "tile" "toothbrush" "transistor" "wood" "zipper")
# ALL_MVTEC_LOCO_AD_CLASSES=("breakfast_box" "juice_bottle" "pushpins" "screw_bag" "splicing_connectors")
CLASSES=("breakfast_box" "juice_bottle" "pushpins" "screw_bag" "splicing_connectors")
EXP_ID="medium&autoencoder"
MODEL_SIZE="medium"
IMAGENET="none"
TRAIN_STEPS=70000
GPUS=(2 3 4 5 6)

echo "📋 실험 구성:"
echo "   - 데이터셋: $DATASET"
echo "   - 실험 ID: $EXP_ID"
echo "   - 모델 크기: $MODEL_SIZE"
echo "   - 총 클래스 수: ${#CLASSES[@]}"
echo

# 병렬 실행을 위한 배열
declare -a PIDS=()

# 각 클래스에 대해 백그라운드로 실행
for i in "${!CLASSES[@]}"; do
    CLASS=${CLASSES[$i]}
    GPU=${GPUS[$i]}
    
    LOG_FILE="$LOG_DIR/efficientad_${CLASS}_gpu${GPU}_$(date +%Y%m%d_%H%M%S).log"
    
    echo "🔧 GPU $GPU에서 $CLASS 훈련 시작... (로그: $LOG_FILE)"
    
    # 백그라운드에서 실행하고 PID 저장
    python src/efficientad.py \
        --dataset $DATASET \
        --cls $CLASS \
        --exp_id $EXP_ID \
        --model_size $MODEL_SIZE \
        --imagenet_train_path $IMAGENET \
        --train_steps $TRAIN_STEPS \
        --gpu $GPU \
        > "$LOG_FILE" 2>&1 &
    
    PIDS+=($!)
    
    echo "   ✅ 프로세스 ID: ${PIDS[$i]}"
    
    # GPU 초기화 시간 확보 (선택적)
    sleep 2
done

echo
echo "🎯 모든 훈련 프로세스가 시작되었습니다!"
echo "📊 실행 중인 프로세스들:"
for i in "${!CLASSES[@]}"; do
    echo "   - ${CLASSES[$i]} (GPU ${GPUS[$i]}): PID ${PIDS[$i]}"
done

echo
echo "⏳ 모든 실험 완료를 기다립니다..."
echo "💡 실시간 로그 확인: tail -f $LOG_DIR/efficientad_[CLASS_NAME]_gpu[N]_*.log"
echo

# 모든 프로세스 완료 대기
for i in "${!PIDS[@]}"; do
    PID=${PIDS[$i]}
    CLASS=${CLASSES[$i]}
    GPU=${GPUS[$i]}
    
    echo "⏰ $CLASS (GPU $GPU, PID $PID) 완료 대기 중..."
    wait $PID
    EXIT_CODE=$?
    
    if [ $EXIT_CODE -eq 0 ]; then
        echo "   ✅ $CLASS 훈련 성공!"
    else
        echo "   ❌ $CLASS 훈련 실패 (종료 코드: $EXIT_CODE)"
    fi
done

echo
echo "🎉 모든 실험이 완료되었습니다!"
echo "📅 완료 시간: $(date)"
echo

# 결과 요약
echo "📊 실험 결과 요약:"
for CLASS in "${CLASSES[@]}"; do
    RESULT_DIR="./experiments/$EXP_ID/$DATASET/$CLASS"
    if [ -d "$RESULT_DIR" ]; then
        echo "   ✅ $CLASS: 결과 저장됨 ($RESULT_DIR)"
    else
        echo "   ❌ $CLASS: 결과 없음"
    fi
done

echo
echo "🔍 로그 파일 위치: $LOG_DIR/"
echo "📁 결과 파일 위치: ./experiments/$EXP_ID/$DATASET/"
echo
echo "다음 단계: 평가 스크립트를 실행하여 성능 측정"
echo "예시: python mvtec_ad_evaluation/evaluate_experiment.py --anomaly_maps_dir ./experiments/$EXP_ID/$DATASET --dataset_base_dir ./MVTEC_AD --output_dir ./eval_results"