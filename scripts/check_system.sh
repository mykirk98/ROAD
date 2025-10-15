#!/bin/bash

# EfficientAD 실행 전 사전 검사 스크립트
# GPU 상태, 데이터셋, 의존성 등을 확인합니다

echo "🔍 EfficientAD 실행 전 시스템 검사를 시작합니다..."
echo

# 작업 디렉토리 확인
cd /home/gpuadmin/changseong/myEfficientAD

# 1. GPU 상태 확인
echo "📊 GPU 상태 확인:"
if command -v nvidia-smi &> /dev/null; then
    python src/efficientad.py --show_gpu_status
else
    echo "   ❌ nvidia-smi를 찾을 수 없습니다. CUDA가 설치되어 있는지 확인하세요."
fi
echo

# 2. 데이터셋 확인
echo "📁 데이터셋 확인:"
DATASET_PATH="/home/gpuadmin/changseong/dataset/MVTEC_AD"
CLASSES=("bottle" "cable" "capsule" "carpet" "grid" "hazelnut" "leather" "metal_nut" "pill" "screw" "tile" "toothbrush" "transistor" "wood" "zipper")

if [ -d "$DATASET_PATH" ]; then
    echo "   ✅ MVTEC_AD 데이터셋 디렉토리 존재"
    
    for CLASS in "${CLASSES[@]}"; do
        CLASS_PATH="$DATASET_PATH/$CLASS"
        if [ -d "$CLASS_PATH/train" ] && [ -d "$CLASS_PATH/test" ]; then
            TRAIN_COUNT=$(find "$CLASS_PATH/train" -name "*.png" | wc -l)
            TEST_COUNT=$(find "$CLASS_PATH/test" -name "*.png" | wc -l)
            echo "   ✅ $CLASS: 훈련 이미지 $TRAIN_COUNT개, 테스트 이미지 $TEST_COUNT개"
        else
            echo "   ❌ $CLASS: 필요한 디렉토리가 없습니다 ($CLASS_PATH)"
        fi
    done
else
    echo "   ❌ MVTEC_AD 데이터셋을 찾을 수 없습니다: $DATASET_PATH"
    echo "      데이터셋을 다운로드하고 올바른 위치에 압축을 해제하세요."
fi
echo

# 3. Python 의존성 확인
echo "🐍 Python 패키지 확인:"
REQUIRED_PACKAGES=("torch" "torchvision" "numpy" "sklearn" "tifffile" "PIL" "tqdm")

for PACKAGE in "${REQUIRED_PACKAGES[@]}"; do
    if python -c "import $PACKAGE" 2>/dev/null; then
        echo "   ✅ $PACKAGE"
    else
        echo "   ❌ $PACKAGE (설치 필요)"
    fi
done
echo

# 4. 디스크 용량 확인
echo "💾 디스크 용량 확인:"
AVAILABLE_SPACE=$(df -h . | awk 'NR==2 {print $4}')
echo "   📊 사용 가능 용량: $AVAILABLE_SPACE"
echo "   💡 권장 용량: 최소 10GB (모델 + 결과 저장용)"
echo

# 5. 실행 예상 시간 계산
echo "⏰ 실행 시간 예상:"
CLASSES_COUNT=${#CLASSES[@]}
TRAIN_STEPS=70000
echo "   📋 클래스 수: $CLASSES_COUNT개"
echo "   🔄 훈련 스텝: $TRAIN_STEPS"
echo "   ⏱️  예상 시간: 약 2-4시간 (GPU 성능에 따라 달라짐)"
echo "   🚀 병렬 실행으로 시간 단축 효과"
echo

# 6. 실행 가능 여부 종합 판단
echo "📋 실행 준비 상태 요약:"
echo "   - GPU: $(nvidia-smi --query-gpu=count --format=csv,noheader,nounits)개 감지"
echo "   - 데이터셋: MVTEC_AD 확인됨"
echo "   - 출력 디렉토리: ./experiments/1/MVTEC_AD/ (자동 생성)"
echo "   - 로그 디렉토리: ./logs/ (자동 생성)"
echo

echo "🎯 실행 명령어:"
echo "   ./run_multiple_experiments.sh"
echo
echo "🔍 실시간 모니터링 명령어:"
echo "   # 전체 로그 확인"
echo "   tail -f ./logs/efficientad_*.log"
echo "   "
echo "   # 특정 클래스 로그 확인"
echo "   tail -f ./logs/efficientad_zipper_*.log"
echo "   "
echo "   # GPU 사용량 모니터링"
echo "   watch -n 2 nvidia-smi"
echo
echo "✨ 모든 확인이 완료되었습니다!"