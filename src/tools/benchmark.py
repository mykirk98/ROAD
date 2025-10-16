from time import time
import numpy as np
import torch.cuda
from torch import nn

def get_pdn(out=384):
    """
    벤치마크용 PDN-medium 모델
    """
    model = nn.Sequential(
        # Conv-1
        nn.Conv2d(in_channels=3, out_channels=256, kernel_size=4),
        nn.ReLU(inplace=True),
        # AvgPool-1
        nn.AvgPool2d(kernel_size=2, stride=2),
        # Conv-2
        nn.Conv2d(in_channels=256, out_channels=512, kernel_size=4),
        nn.ReLU(inplace=True),
        # AvgPool-2
        nn.AvgPool2d(kernel_size=2, stride=2),
        # Conv-3
        nn.Conv2d(in_channels=512, out_channels=512, kernel_size=1),
        nn.ReLU(inplace=True),
        # Conv-4
        nn.Conv2d(in_channels=512, out_channels=512, kernel_size=3),
        nn.ReLU(inplace=True),
        # Conv-5
        nn.Conv2d(in_channels=512, out_channels=out, kernel_size=4),
        nn.ReLU(inplace=True),
        # Conv-6
        nn.Conv2d(in_channels=out, out_channels=out, kernel_size=1)
    )
    
    return model

def get_ae():
    """
    벤치마크용 AutoEncoder 모델
    """
    # common.py에서와 다르게 Dropout이 없는 이유:
            # 추론만 수행하기 때문에 Dropout이 필요 없음, Dropout은 훈련 시 과적합 방지용
    model = nn.Sequential(
        # ENCODER
        # EncConv-1
        nn.Conv2d(in_channels=3, out_channels=32, kernel_size=4, stride=2, padding=1),
        nn.ReLU(inplace=True),
        # EncConv-2
        nn.Conv2d(in_channels=32, out_channels=32, kernel_size=4, stride=2, padding=1),
        nn.ReLU(inplace=True),
        # EncConv-3
        nn.Conv2d(in_channels=32, out_channels=64, kernel_size=4, stride=2, padding=1),
        nn.ReLU(inplace=True),
        # EncConv-4
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=4, stride=2, padding=1),
        nn.ReLU(inplace=True),
        # EncConv-5
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=4, stride=2, padding=1),
        nn.ReLU(inplace=True),
        # EncConv-6
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=8),
        # DECODER
        # Bilinear-1
        nn.Upsample(size=3, mode='bilinear'),
        # DecConv-1
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=4, stride=1, padding=2),
        nn.ReLU(inplace=True),
        # Bilinear-2
        nn.Upsample(size=8, mode='bilinear'),
        # DecConv-2
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=4, stride=1, padding=2),
        nn.ReLU(inplace=True),
        # Bilinear-3
        nn.Upsample(size=15, mode='bilinear'),
        # DecConv-3
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=4, stride=1, padding=2),
        nn.ReLU(inplace=True),
        # Bilinear-4
        nn.Upsample(size=32, mode='bilinear'),
        # DecConv-4
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=4, stride=1, padding=2),
        nn.ReLU(inplace=True),
        # Bilinear-5
        nn.Upsample(size=63, mode='bilinear'),
        # DecConv-5
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=4, stride=1, padding=2),
        nn.ReLU(inplace=True),
        # Bilinear-6
        nn.Upsample(size=127, mode='bilinear'),
        # DecConv-6
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=4, stride=1, padding=2),
        nn.ReLU(inplace=True),
        # Bilinear-7
        nn.Upsample(size=56, mode='bilinear'),
        # DecConv-7
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1),
        nn.ReLU(inplace=True),
        # DecConv-8
        nn.Conv2d(in_channels=64, out_channels=384, kernel_size=3, stride=1, padding=1)
    )
    
    return model

# GPU 사용 가능 여부 확인
gpu = torch.cuda.is_available()

# 모델 초기화 (EfficientAD의 3가지 핵심 네트워크)
autoencoder = get_ae()          # 오토인코더: 이미지 재구성용 (384 채널 출력)
teacher = get_pdn(out=384)          # 교사 네트워크: 사전훈련된 기준 모델 (384 채널 출력)
student = get_pdn(out=768)          # 학생 네트워크: 384(teacher용) + 384(autoencoder용) = 768 채널

# 추론 모드로 설정 (배치 정규화, 드롭아웃 비활성화)
autoencoder = autoencoder.eval()  # 추론 모드: Dropout, BatchNorm 고정
teacher = teacher.eval()          # 추론 모드: 평가용 상태로 설정
student = student.eval()          # 추론 모드: 학습하지 않고 추론만

# GPU 최적화: Half Precision (Float16) 사용으로 속도 향상
if gpu == True:
    autoencoder.half().cuda()     # Float32 → Float16 변환 + GPU 메모리 로드
    teacher.half().cuda()         # 메모리 사용량 50% 감소, 속도 2배 향상
    student.half().cuda()         # NVIDIA GPU의 Tensor Core 활용 가능

# 정규화 상수 (실제 추론에서 사용되는 값들)
quant_mult = torch.e             # 자연상수 e ≈ 2.718 (곱셈 정규화 계수)
quant_add = torch.pi             # 원주율 π ≈ 3.14159 (덧셈 정규화 계수)

# 벤치마크 루프: 그래디언트 계산 비활성화로 메모리 및 속도 최적화
with torch.no_grad():           # 역전파 비활성화 → 메모리 절약 + 속도 향상
    times = []                  # 각 추론 시간을 저장할 리스트
    
    # 2000번 반복 측정 (처음 1000번은 warm-up, 나중 1000번으로 평균 계산)
    for rep in range(2000):
        # 랜덤 입력 이미지 생성 (실제 이미지 로딩 시간 제외)
        # GPU용: Float16, CPU용: Float32로 데이터 타입 최적화
        # image는 실제 이미지가 아니고 테스트용 랜덤 값을 갖는 텐서
        image = torch.randn(1, 3, 256, 256, dtype=torch.float16 if gpu else torch.float32)
        # 1, 3, 256, 256 -> (Batch, Channel, Height, Width)
        # 배치 크기가 필요한 이유: Conv2d, Pooling 등은 4차원 입력 필요
        
        # 시간 측정 시작점
        start = time()
        
        # GPU 사용 시 이미지를 GPU 메모리로 복사
        if gpu:
            image = image.cuda()

        # EfficientAD 추론 파이프라인 (실제 이상 탐지 과정)
        
        # 1단계: Teacher와 Student 네트워크 순전파
        teacher_output = teacher(image)          # 교사 출력: (1, 384, H, W)
        student_output = student(image)          # 학생 출력: (1, 768, H, W)
        
        # 2단계: Student-Teacher 이상 맵 생성
        # Student의 첫 384 채널과 Teacher 출력 비교
        student_map = torch.mean(input=(teacher_output - student_output[:, :384])**2, dim=1)  # MSE 계산 후 채널 차원 평균
        
        # 3단계: Autoencoder 추론
        autoeEcoder_output = autoencoder(image)     # 오토인코더 출력: (1, 384, H, W)
        
        # 4단계: Student-Autoencoder 이상 맵 생성
        # Student의 나머지 384 채널과 Autoencoder 출력 비교
        autoEncoder_map = torch.mean(input=(autoeEcoder_output - student_output[:, 384:])**2, dim=1)  # MSE 계산 후 채널 차원 평균
        
        # 5단계: 이상 맵 정규화 (실제 시스템에서 사용되는 후처리)
        student_map = student_map * quant_mult + quant_add    # Student-Teacher 맵 스케일링
        autoEncoder_map = autoEncoder_map * quant_mult + quant_add    # Student-Autoencoder 맵 스케일링
        
        # 6단계: 최종 이상 맵 생성 (두 맵의 합)
        result_map = student_map + autoEncoder_map                # 최종 anomaly map
        
        # 7단계: CPU로 결과 복사 (실제 사용에서 필요한 과정)
        result_on_cpu = result_map.cpu().numpy()   # GPU → CPU 복사 + NumPy 변환
        
        # 시간 측정 종료 및 기록
        timed = time() - start      # 전체 추론 시간 계산 (ms 단위)
        times.append(timed)         # 시간 리스트에 추가

# 결과 출력: 마지막 1000번의 평균 시간 (초기 1000번은 warm-up으로 제외)
avg_seconds = np.mean(a=times[-1000:])  # 단위: 초(second), 논문에서는 ms로 표기
print(avg_seconds)