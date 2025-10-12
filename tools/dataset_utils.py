import os
import itertools
from torchvision.datasets import ImageFolder
from torchvision import transforms
from constants import *
from image_transforms import create_train_transform_function, get_penalty_transform
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from tools.gpu_utils import is_cuda_device






# =============================================================================
# Custom Dataset Classes
# =============================================================================

class ImageFolderWithoutTarget(ImageFolder):
    """
    레이블 없이 이미지만 반환하는 ImageFolder 서브클래스
    PyTorch는 ImageFolder가 (이미지, 레이블) 튜플을 반환하도록 설계되어 있음
    PyTorch는 라벨 없이 불러오는 기능을 따로 제공하지 않음
    """
    def __getitem__(self, index):   # __getitem__ : 인덱스로 접근할 때 호출되는 메서드
        sample, target = super().__getitem__(index)
        # 이미지만 반환
        return sample


class ImageFolderWithPath(ImageFolder):
    """
    레이블과 경로를 모두 반환하는 ImageFolder 서브클래스
    PyTorch는 ImageFolder가 (이미지, 레이블) 튜플을 반환하도록 설계되어 있음
    PyTorch는 경로를 함께 반환하는 기능을 따로 제공하지 않음
    """
    def __getitem__(self, index: int) -> tuple:
        path, target = self.samples[index]
        sample, target = super().__getitem__(index)
        # 이미지, 타겟, 경로 모두 반환
        return sample, target, path


def InfiniteDataloader(loader: DataLoader) -> iter:
    """
    무한으로 데이터를 제공하는 제너레이터
    DataLoader는 기본적으로 epoch마다 데이터를 한 번씩만 순회
    무한히 데이터를 제공하려면 epoch가 끝날 때마다 다시 처음부터 시작해야 함
    
    Args:
        loader: PyTorch DataLoader 객체
        
    Yields:
        배치 데이터를 무한히 반복하여 제공
    """
    iterator = iter(loader)
    
    while True:
        try:
            # 다음 배치 반환
            yield next(iterator)
        # 데이터가 끝나면
        except StopIteration:
            # 다시 처음부터 시작
            iterator = iter(loader)


# =============================================================================
# Dataset Utility Functions
# =============================================================================

def get_dataset_path(dataset: str, cls: str) -> str:
    """
    데이터셋 경로가 존재하는지 검증하고 유효한 경로를 반환
    
    Args:
        dataset (str): 데이터셋 루트 경로
        cls (str): 하위 클래스 이름 (예: "bottle", "cable" 등)
    
    Returns:
        str: 유효한 데이터셋 경로
    
    Raises:
        Exception: 경로가 존재하지 않을 때
    """
    if os.path.exists(os.path.join(dataset, cls)):
        return str(os.path.join(dataset, cls))
    else:
        raise Exception(f"데이터셋 경로 오류: {dataset}/{cls} 폴더가 존재하지 않습니다.")


def make_output_dir(config, isTrain: bool) -> str:
    """
    실험 결과를 저장할 디렉토리 생성 및 경로 반환
    
    Args:
        config: 설정 객체 (dataset, cls, exp_id 포함)
        isTrain (bool): True면 훈련용, False면 테스트용 디렉토리 생성
    
    Returns:
        str: 생성된 디렉토리 경로
    """
    tail = "train" if isTrain else "test"
    shorty = "AD" if config.dataset == "MVTEC_AD" else "LOCO"

    output_dir = os.path.join("experiments", f"{config.exp_id}_{shorty}_{config.cls}", tail)
    os.makedirs(output_dir)
    
    return output_dir


def create_teacher_norm_loader(config) -> DataLoader:
    """
    Teacher 정규화를 위한 데이터로더 생성 (통계량 계산 전용)
    
    Args:
        config: 설정 객체 (dataset, cls 포함)

    Returns:
        DataLoader: Teacher 정규화용 데이터로더 (최적화된 설정으로 생성)
    """
    dataset_path = get_dataset_path(config.dataset, config.cls)
    train_transform = create_train_transform_function(IMG_SIZE)

    # 전체 훈련 데이터셋 로드 (teacher 통계량 계산을 위해)
    full_train_set = ImageFolderWithoutTarget(
        root=os.path.join(dataset_path, 'train'),
        transform=transforms.Lambda(train_transform)
    )
    
    # Teacher 정규화용: 실험 결과에 따른 최적 설정 (batch_size=1이 가장 빠름)
    normalization_loader = DataLoader(dataset=full_train_set,
                                      batch_size=1,   # 실험 결과: batch_size=1이 가장 빠르고 정확함
                                      shuffle=False,  # 통계량 계산에는 순서 무관
                                      num_workers=4,
                                      pin_memory=True
                                      )
    
    return normalization_loader


def create_train_val_loaders(config) -> tuple:
    """
    훈련 및 검증 데이터로더 생성 (실제 학습용)
    
    Args:
        config: 설정 객체 (dataset, cls 포함)

    Returns:
        tuple: (train_loader_infinite, validation_loader)
    """
    dataset_path = get_dataset_path(config.dataset, config.cls)
    train_transform = create_train_transform_function(IMG_SIZE)

    full_train_set = ImageFolderWithoutTarget(root=os.path.join(dataset_path, 'train'),
                                              transform=transforms.Lambda(train_transform))
    
    # MVTec AD는 검증 세트가 따로 제공되지 않음
    if config.dataset == "MVTEC_AD":
        # 훈련 셋의 10%를 검증 세트로 분할
        train_size = int(0.9 * len(full_train_set))
        val_size = len(full_train_set) - train_size
        rng = torch.Generator().manual_seed(SEED)  # 재현성을 위해 시드 고정
        
        # 훈련 셋과 검증 셋으로 분할
        train_set, val_set = torch.utils.data.random_split(dataset=full_train_set,
                                                           lengths=[train_size, val_size],
                                                           generator=rng)
    # MVTec LOCO는 검증 세트가 따로 제공됨
    elif config.dataset == "MVTEC_LOCO_AD":
        train_set = full_train_set
        # 검증 세트는 별도로 불러옴
        val_set = ImageFolderWithoutTarget(root=os.path.join(dataset_path, 'validation'),
                                           transform=transforms.Lambda(train_transform))
    else:
        raise Exception(f"지원하지 않는 데이터셋: {config.dataset}")
    
    # 실제 훈련용 데이터로더 생성
    train_loader = DataLoader(dataset=train_set,
                              batch_size=1,
                              shuffle=True,
                              num_workers=4,
                              pin_memory=True)
    
    train_loader_inf = InfiniteDataloader(train_loader)
    
    val_loader = DataLoader(dataset=val_set,
                            batch_size=1)
    
    return train_loader_inf, val_loader


def set_penalty_loader(imagenet_train_path: str):
    """
    ImageNet 사전훈련 패널티를 위한 데이터로더 설정
    
    Args:
        imagenet_train_path (str): ImageNet 훈련 데이터 경로 ('none'이면 패널티 비활성화)
        image_size (int): 이미지 크기 (기본값: IMG_SIZE)
    
    Returns:
        InfiniteDataloader or itertools.repeat: 패널티 데이터로더 또는 None 반복자
    """
    if imagenet_train_path == 'none':
        # 패널티 비활성화: None을 무한히 반복하는 iterator 반환
        return itertools.repeat(None)
    else:
        # ImageNet 패널티 활성화: 실제 데이터로더 생성
        penalty_transform = get_penalty_transform(IMG_SIZE)
        penalty_set = ImageFolderWithoutTarget(root=imagenet_train_path,
                                               transform=penalty_transform)
        penalty_loader = DataLoader(dataset=penalty_set,
                                    batch_size=1,
                                    shuffle=True,
                                    num_workers=4,
                                    pin_memory=True)
        
        return InfiniteDataloader(loader=penalty_loader)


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


#################### 모듈 테스트용 코드 ####################
if __name__ == "__main__":
    print("=== dataset_utils 테스트 ===")
    try:
        path = get_dataset_path("MVTEC_AD", "bottle")
        print(f"데이터셋 경로가 유효합니다: {path}")
    except Exception as e:
        print(e)