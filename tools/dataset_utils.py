import os
from tools.data_loaders import ImageFolderWithoutTarget, InfiniteDataloader
from torchvision import transforms
from constants import *
from image_transforms import create_train_transform_function
import torch
from torch.utils.data import DataLoader





def get_dataset_path(dataset, cls) -> str:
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


def make_output_dir(config, isTrain) -> str:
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


def set_train_val_loader(config) -> tuple:
    """
    훈련 및 검증 데이터로더 생성
    Args:
        config: 설정 객체 (dataset, cls 포함)

    Returns:
        tuple: 훈련 및 검증 데이터로더
    """
    dataset_path = get_dataset_path(config.dataset, config.cls)
    # 학습 및 검증에 사용할 이미지 변환 함수 생성
    # 기능: 이미지 크기 조정 및 정규화
    train_transform = create_train_transform_function(IMG_SIZE)

    full_train_set = ImageFolderWithoutTarget(
                                root=os.path.join(dataset_path, 'train'),
                                transform=transforms.Lambda(train_transform)
    )
    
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
    
    # 데이터로더 생성
    train_loader = DataLoader(dataset=train_set,
                              batch_size=1,
                              shuffle=True,
                              num_workers=4,
                              pin_memory=True)
    train_loader_inf = InfiniteDataloader(train_loader)
    val_loader = DataLoader(dataset=val_set,
                            batch_size=1)
    
    return train_loader, train_loader_inf, val_loader


#################### 모듈 테스트용 코드 ####################
if __name__ == "__main__":
    print("=== dataset_utils 테스트 ===")
    try:
        path = get_dataset_path("MVTEC_AD", "bottle")
        print(f"데이터셋 경로가 유효합니다: {path}")
    except Exception as e:
        print(e)