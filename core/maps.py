import torch
from tqdm import tqdm
from tools.gpu_utils import is_cuda_device
from constants import OUT_CHANNELS



@torch.no_grad()
def compute_local_N_global_maps(image: torch.Tensor,        teacher: torch.nn.Module,
                                student: torch.nn.Module,   autoencoder: torch.nn.Module,
                                teacher_mean: torch.Tensor, teacher_std: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Local (student-teacher) 및 Global (student-autoencoder) anomaly map을 계산
    
    Args:
        image: 입력 이미지 배치 (B, 3, H, W)
        teacher: 사전 훈련된 teacher 모델 (eval 모드)
        student: 훈련된 student 모델 (eval 모드)
        autoencoder: 훈련된 autoencoder 모델 (eval 모드)
        teacher_mean: teacher 출력의 채널별 평균 (1, C, 1, 1)
        teacher_std: teacher 출력의 채널별 표준편차 (1, C, 1, 1)
        
    Returns:
        tuple: (local_map, global_map)
            - local_map: Student-Teacher 기반 이상 맵 (B, 1, H, W)
            - global_map: Autoencoder 기반 이상 맵 (B, 1, H, W)
    """
    # teacher 출력 정규화
    teacher_output = teacher(image)
    teacher_output = (teacher_output - teacher_mean) / teacher_std
    # student 및 autoencoder 출력 계산
    student_output = student(image)
    autoencoder_output = autoencoder(image)
    # local_map 계산
    local_map = torch.mean((teacher_output - student_output[:, :OUT_CHANNELS]) ** 2, dim=1, keepdim=True)
    # global_map 계산
    global_map = torch.mean((autoencoder_output - student_output[:, OUT_CHANNELS:]) ** 2, dim=1, keepdim=True)

    return local_map, global_map


@torch.no_grad()
def combine_anomaly_maps(local_map: torch.Tensor, global_map: torch.Tensor,
                         q_st_start: float, q_st_end: float,
                         q_ae_start: float, q_ae_end: float) -> torch.Tensor:
    """
    정규화된 local/global anomaly map을 결합하여 최종 anomaly map 생성

    Args:
        local_map: Student-Teacher 기반 anomaly map (B, 1, H, W)
        global_map: Autoencoder 기반 anomaly map (B, 1, H, W)
        q_st_start: Student-Teacher map 정규화 시작 값
        q_st_end: Student-Teacher map 정규화 끝 값
        q_ae_start: Autoencoder map 정규화 시작 값
        q_ae_end: Autoencoder map 정규화 끝 값

    Returns:
        combined_map: 정규화된 이상 맵의 평균 결합 (B, 1, H, W)
    """
    local_map = 0.1 * (local_map - q_st_start) / (q_st_end - q_st_start)
    global_map = 0.1 * (global_map - q_ae_start) / (q_ae_end - q_ae_start)
    combined_map = 0.5 * local_map + 0.5 * global_map

    return combined_map



@torch.no_grad()
def map_normalization(validation_loader, teacher, student, autoencoder,
                      teacher_mean, teacher_std, desc='Map normalization', device=None):
    
    local_maps = []     # X_ST
    global_maps = []    # X_AE
    
    for image, _ in tqdm(validation_loader, desc=desc):
        if is_cuda_device(device):
            image = image.to(device)

        # 이상 맵 계산
        local_map, global_map = compute_local_N_global_maps(image, teacher, student, autoencoder, teacher_mean, teacher_std)

        local_maps.append(local_map)
        global_maps.append(global_map)
        
    # (N, 1, H, W) → (N * H * W,) 형태로 결합
    local_maps = torch.cat(local_maps)  # (N, 1, H, W)
    global_maps = torch.cat(global_maps)

    # 분위수(quantile) 계산
    q_st_start = torch.quantile(local_maps, q=0.9)
    q_st_end = torch.quantile(local_maps, q=0.995)
    q_ae_start = torch.quantile(global_maps, q=0.9)
    q_ae_end = torch.quantile(global_maps, q=0.995)

    return q_st_start, q_st_end, q_ae_start, q_ae_end