"""
정규화 관련 알고리즘 함수들
EfficientAD에서 사용되는 다양한 정규화 기법들을 구현
"""
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from tools.gpu_utils import is_cuda_device


@torch.no_grad()    # 단순 통계 계산 목적 - 그래디언트 계산 안함
def teacher_normalization(teacher: torch.nn.Module, train_loader: DataLoader, device=None) -> tuple:
    """
    Teacher 네트워크의 출력을 정규화하기 위한 채널별 평균과 표준편차 계산
    
    EfficientAD에서 Teacher-Student 학습의 안정성을 위해 Teacher 출력을 Z-score 정규화합니다.
    각 채널별로 독립적인 통계를 계산하여 채널 간 불균형을 해결합니다.
    
    Args:
        teacher: 사전 훈련된 teacher 모델 (eval 모드)
        train_loader: 훈련 데이터로더
        device: 모델과 데이터를 로드할 디바이스 (CPU 또는 GPU)
    
    Returns:
        tuple: (channel_mean, channel_std)
            - channel_mean: 각 채널의 평균값 (1, C, 1, 1) 형태의 텐서
            - channel_std: 각 채널의 표준편차값 (1, C, 1, 1) 형태의 텐서
    """
    # 한 번의 반복문으로 평균과 분산을 동시에 계산 (성능 개선)
    mean_outputs = []
    teacher_outputs = []  # Teacher 출력을 저장하여 두 번째 패스에서 재사용
    
    # 1단계: 평균 계산 및 출력 저장
    for train_image, _ in tqdm(train_loader, desc='Computing teacher mean'):
        if is_cuda_device(device):
            train_image = train_image.to(device)
        
        teacher_output = teacher(train_image)   # (B, C, H, W) = (1, 384, 64, 64)
        teacher_outputs.append(teacher_output.cpu())  # GPU 메모리 절약을 위해 CPU로 이동
        
        mean_output = torch.mean(teacher_output, dim=[0, 2, 3]) # (384,) - 해당 채널의 평균
        mean_outputs.append(mean_output.cpu())
    
    # 전체 데이터셋의 채널별 평균 계산
    channel_mean = torch.mean(torch.stack(mean_outputs), dim=0)
    channel_mean = channel_mean[None, :, None, None]    # (1, 384, 1, 1) 형태로 reshape
    
    # GPU에 있으면 GPU로 이동
    if is_cuda_device(device):
        channel_mean = channel_mean.to(device)
    
    # 2단계: 저장된 출력으로 분산 계산
    mean_distances = []
    for teacher_output in tqdm(teacher_outputs, desc='Computing teacher std'):
        if is_cuda_device(device):
            teacher_output = teacher_output.to(device)
        
        # 채널별 분산 계산
        distance = (teacher_output - channel_mean) ** 2
        mean_distance = torch.mean(distance, dim=[0, 2, 3]) # (384,) - 해당 채널의 분산
        mean_distances.append(mean_distance.cpu())
    
    # 전체 데이터셋의 채널별 분산 및 표준편차 계산
    channel_var = torch.mean(torch.stack(mean_distances), dim=0)
    channel_var = channel_var[None, :, None, None]  # (1, 384, 1, 1) 형태로 reshape
    channel_std = torch.sqrt(channel_var)  # 채널별 표준편차
    
    # 최종 결과를 적절한 디바이스로 이동
    if is_cuda_device(device):
        channel_mean = channel_mean.to(device)
        channel_std = channel_std.to(device)

    return channel_mean, channel_std


def map_normalization(validation_loader, teacher, student, autoencoder,
                      teacher_mean, teacher_std, desc='Map normalization', device=None):
    """
    Anomaly map 정규화를 위한 quantile 계산
    
    Args:
        validation_loader: 검증 데이터로더
        teacher: Teacher 모델
        student: Student 모델  
        autoencoder: Autoencoder 모델
        teacher_mean: Teacher 평균
        teacher_std: Teacher 표준편차
        desc: 진행률 표시 설명
        device: 디바이스
        
    Returns:
        tuple: (q_st_start, q_st_end, q_ae_start, q_ae_end) quantile 값들
    """
    # 이 함수는 efficientad.py에 현재 구현되어 있음
    # 나중에 필요하면 여기로 이동 가능
    pass