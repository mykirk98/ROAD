from torch import nn
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from tools.gpu_utils import is_cuda_device



def get_pdn_small(out_channels=384, padding=False):
    if padding == True:
        pad_mult = 1
    else:
        pad_mult = 0

    model = nn.Sequential(
        # Conv-1
        nn.Conv2d(in_channels=3, out_channels=128, kernel_size=4, padding=3 * pad_mult),
        nn.ReLU(inplace=True),
        # AvgPool-1
        nn.AvgPool2d(kernel_size=2, stride=2, padding=1 * pad_mult),
        # Conv-2
        nn.Conv2d(in_channels=128, out_channels=256, kernel_size=4, padding=3 * pad_mult),
        nn.ReLU(inplace=True),
        # AvgPool-2
        nn.AvgPool2d(kernel_size=2, stride=2, padding=1 * pad_mult),
        # Conv-3
        nn.Conv2d(in_channels=256, out_channels=256, kernel_size=3, padding=1 * pad_mult),
        nn.ReLU(inplace=True),
        # Conv-4
        nn.Conv2d(in_channels=256, out_channels=out_channels, kernel_size=4)
    )
    
    return model

def get_pdn_medium(out_channels=384, padding=False):
    if padding == True:
        pad_mult = 1
    else:
        pad_mult = 0
        
    model = nn.Sequential(
        # Conv-1
        nn.Conv2d(in_channels=3, out_channels=256, kernel_size=4, padding=3 * pad_mult),
        nn.ReLU(inplace=True),
        # AvgPool-1
        nn.AvgPool2d(kernel_size=2, stride=2, padding=1 * pad_mult),
        # Conv-2
        nn.Conv2d(in_channels=256, out_channels=512, kernel_size=4, padding=3 * pad_mult),
        nn.ReLU(inplace=True),
        # AvgPool-2
        nn.AvgPool2d(kernel_size=2, stride=2, padding=1 * pad_mult),
        # Conv-3
        nn.Conv2d(in_channels=512, out_channels=512, kernel_size=1),
        nn.ReLU(inplace=True),
        # Conv-4
        nn.Conv2d(in_channels=512, out_channels=512, kernel_size=3, padding=1 * pad_mult),
        nn.ReLU(inplace=True),
        # Conv-5
        nn.Conv2d(in_channels=512, out_channels=out_channels, kernel_size=4),
        nn.ReLU(inplace=True),
        # Conv-6
        nn.Conv2d(in_channels=out_channels, out_channels=out_channels, kernel_size=1)
    )
    
    return model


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