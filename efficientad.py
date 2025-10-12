import numpy as np
import tifffile # tiff 이미지 저장용
import torch
import argparse
import itertools
import os
import random
from tqdm import tqdm
from core.teacher import get_pdn_small, get_pdn_medium, teacher_normalization
from core.autoencoder import get_autoencoder
from tools.dataset_utils import (ImageFolderWithPath, 
                                get_dataset_path, make_output_dir, 
                                create_teacher_norm_loader, create_train_val_loaders,
                                set_penalty_loader)
from sklearn.metrics import roc_auc_score
from tools.gpu_utils import setup_gpu_device, print_gpu_status, is_cuda_device 
from image_transforms import get_default_transform
from constants import *





def myArgParser():
    parser = argparse.ArgumentParser()
    parser.add_argument('-d', '--dataset', default='MVTEC_AD', choices=['MVTEC_AD', 'MVTEC_LOCO_AD'])
    parser.add_argument('-c', '--cls', default='bottle', help='One of 15 sub-datasets of Mvtec AD or 5 sub-datasets of Mvtec LOCO')
    parser.add_argument('-o', '--exp_id', default='1')
    parser.add_argument('-m', '--model_size', default='small', choices=['small', 'medium'])
    parser.add_argument('-i', '--imagenet_train_path', default='none', help='Set to "none" to disable ImageNet pretraining penalty. Or see README.md to download ImageNet and set to ImageNet path')
    parser.add_argument('-t', '--train_steps', type=int, default=70000)
    parser.add_argument('-g', '--gpu', type=int, default=None, help='Preferred GPU ID (e.g., 0, 1, 2). If not specified or busy, auto-select best available GPU.')
    parser.add_argument('--gpu_memory_threshold', type=float, default=80.0, help='GPU memory usage threshold (%) for auto-selection (default: 80.0)')
    parser.add_argument('--show_gpu_status', action='store_true', help='Show all GPU status and exit')
    return parser.parse_args()


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)

    config = myArgParser()
    # GPU 상태 확인 옵션
    if config.show_gpu_status:
        print_gpu_status()
        return

    # 이미지 변환 함수 생성
    default_transform = get_default_transform(IMG_SIZE)

    # GPU 디바이스 설정
    device, selected_gpu = setup_gpu_device(
                                preferred_gpu=config.gpu,
                                memory_threshold=config.gpu_memory_threshold,
                                verbose=True)

    print(f"-훈련 설정:")
    print(f"    - 데이터셋: {config.dataset}/{config.cls}")
    print(f"    - 모델 크기: {config.model_size}")
    print(f"    - 디바이스: {device}")
    print(f"    - 훈련 스텝: {config.train_steps:,}")
    print(f"    - ImageNet 패널티: {'활성화' if config.imagenet_train_path != 'none' else '비활성화'}")
    print()

    # 데이터셋 경로 검증
    dataset_path = get_dataset_path(config.dataset, config.cls)

    # train 및 test 출력 디렉토리 생성
    train_output_dir = make_output_dir(config, isTrain=True)
    test_output_dir = make_output_dir(config, isTrain=False)

    # 학습, 검증 데이터로더 생성 (실제 훈련용)
    train_loader_infinite, validation_loader = create_train_val_loaders(config)
    # 테스트 데이터셋 생성
    test_set = ImageFolderWithPath(os.path.join(dataset_path, 'test'))

    # ImageNet 패널티 데이터로더 설정
    penalty_loader_infinite = set_penalty_loader(config.imagenet_train_path)

    # 모델 초기화
    if config.model_size == 'small':
        teacher = get_pdn_small(OUT_CHANNELS)
        student = get_pdn_small(2 * OUT_CHANNELS)
        weights_path = 'models/teacher_small.pth'
    elif config.model_size == 'medium':
        teacher = get_pdn_medium(OUT_CHANNELS)
        student = get_pdn_medium(2 * OUT_CHANNELS)
        weights_path = 'models/teacher_medium.pth'
    else:
        raise Exception(f"Unsupported model_size: {config.model_size}")
    autoencoder = get_autoencoder(OUT_CHANNELS)
    
    # teacher 사전 훈련된 가중치 로드
    state_dict = torch.load(weights_path, map_location='cpu')
    teacher.load_state_dict(state_dict)
    print(f"Loaded teacher weights from: {weights_path}")

    # teacher는 frozen, student와 autoencoder는 훈련
    teacher.eval()
    student.train()
    autoencoder.train()

    # 모델을 GPU로 이동
    if is_cuda_device(device):
        teacher.to(device)
        student.to(device)
        autoencoder.to(device)
        print(f"모든 모델이 {device}로 이동되었습니다.")

    # teacher의 채널별 평균과 표준편차 계산
    teacher_norm_loader = create_teacher_norm_loader(config)
    teacher_mean, teacher_std = teacher_normalization(teacher, teacher_norm_loader, device=device)

    # 옵티마이저, 스케줄러 초기화
    optimizer = torch.optim.Adam(params=itertools.chain(student.parameters(),
                                                        autoencoder.parameters()
                                                        ),
                                 lr=1e-4,   weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer=optimizer,
                                                step_size=int(0.95 * config.train_steps),
                                                gamma=0.1)
    
    
    print("==========훈련 시작==========")
    tqdm_obj = tqdm(range(config.train_steps))
    for iteration, (image_st, image_ae), image_penalty in zip(tqdm_obj, train_loader_infinite, penalty_loader_infinite):
        if is_cuda_device(device):
            image_st = image_st.to(device)
            image_ae = image_ae.to(device)
            if image_penalty is not None:
                image_penalty = image_penalty.to(device)
        with torch.no_grad():
            teacher_output_st = teacher(image_st)
            teacher_output_st = (teacher_output_st - teacher_mean) / teacher_std
        student_output_st = student(image_st)[:, :OUT_CHANNELS]
        distance_st = (teacher_output_st - student_output_st) ** 2
        d_hard = torch.quantile(distance_st, q=0.999)
        loss_hard = torch.mean(distance_st[distance_st >= d_hard])

        if image_penalty is not None:
            student_output_penalty = student(image_penalty)[:, :OUT_CHANNELS]
            loss_penalty = torch.mean(student_output_penalty**2)
            loss_st = loss_hard + loss_penalty
        else:
            loss_st = loss_hard

        ae_output = autoencoder(image_ae)
        with torch.no_grad():
            teacher_output_ae = teacher(image_ae)
            teacher_output_ae = (teacher_output_ae - teacher_mean) / teacher_std
        student_output_ae = student(image_ae)[:, OUT_CHANNELS:]
        distance_ae = (teacher_output_ae - ae_output)**2
        distance_stae = (ae_output - student_output_ae)**2
        loss_ae = torch.mean(distance_ae)
        loss_stae = torch.mean(distance_stae)
        loss_total = loss_st + loss_ae + loss_stae

        optimizer.zero_grad()
        loss_total.backward()
        optimizer.step()
        scheduler.step()

        if iteration % 10 == 0:
            tqdm_obj.set_description(
                "Current loss: {:.4f}  ".format(loss_total.item()))

        if iteration % 1000 == 0:
            torch.save(teacher, os.path.join(train_output_dir,
                                             'teacher_tmp.pth'))
            torch.save(student, os.path.join(train_output_dir,
                                             'student_tmp.pth'))
            torch.save(autoencoder, os.path.join(train_output_dir,
                                                 'autoencoder_tmp.pth'))

        if iteration % 10000 == 0 and iteration > 0:
            # run intermediate evaluation
            teacher.eval()
            student.eval()
            autoencoder.eval()

            q_st_start, q_st_end, q_ae_start, q_ae_end = map_normalization(
                validation_loader=validation_loader, teacher=teacher,
                student=student, autoencoder=autoencoder,
                teacher_mean=teacher_mean, teacher_std=teacher_std,
                desc='Intermediate map normalization', device=device)
            auc = inference(
                test_set=test_set, teacher=teacher, student=student,
                autoencoder=autoencoder, teacher_mean=teacher_mean,
                teacher_std=teacher_std, q_st_start=q_st_start,
                q_st_end=q_st_end, q_ae_start=q_ae_start, q_ae_end=q_ae_end,
                test_output_dir=None, desc='Intermediate inference', device=device,
                default_transform=default_transform)
            print('Intermediate image auc: {:.4f}'.format(auc))

            # teacher frozen
            teacher.eval()
            student.train()
            autoencoder.train()

    teacher.eval()
    student.eval()
    autoencoder.eval()

    torch.save(teacher, os.path.join(train_output_dir, 'teacher_final.pth'))
    torch.save(student, os.path.join(train_output_dir, 'student_final.pth'))
    torch.save(autoencoder, os.path.join(train_output_dir,
                                         'autoencoder_final.pth'))

    q_st_start, q_st_end, q_ae_start, q_ae_end = map_normalization(
        validation_loader=validation_loader, teacher=teacher, student=student,
        autoencoder=autoencoder, teacher_mean=teacher_mean,
        teacher_std=teacher_std, desc='Final map normalization', device=device)
    auc = inference(
        test_set=test_set, teacher=teacher, student=student,
        autoencoder=autoencoder, teacher_mean=teacher_mean,
        teacher_std=teacher_std, q_st_start=q_st_start, q_st_end=q_st_end,
        q_ae_start=q_ae_start, q_ae_end=q_ae_end,
        test_output_dir=test_output_dir, desc='Final inference', device=device,
        default_transform=default_transform)
    print('Final image auc: {:.4f}'.format(auc))

@torch.no_grad()
def inference(test_set, teacher, student, autoencoder, teacher_mean, teacher_std,
              q_st_start, q_st_end, q_ae_start, q_ae_end, test_output_dir=None,
              desc='Running inference', device=None, default_transform=None):
    if default_transform is None:
        default_transform = get_default_transform(256)
        
    y_true = []
    y_score = []
    
    for image, target, path in tqdm(test_set, desc=desc):
        orig_width = image.width
        orig_height = image.height

        image = default_transform(image).unsqueeze(0)  # shape: (1, 3, H, W)

        if is_cuda_device(device):
            image = image.to(device)

        # 🔄 1단계: compute anomaly maps
        local_map, global_map = compute_local_N_global_maps(image, teacher, student, autoencoder, teacher_mean, teacher_std)

        # 🔄 2단계: combine them
        map_combined = combine_anomaly_maps(local_map, global_map, q_st_start, q_st_end, q_ae_start, q_ae_end)

        # resize to original image size
        map_combined = torch.nn.functional.pad(map_combined, (4, 4, 4, 4))
        map_combined = torch.nn.functional.interpolate(map_combined,
                                                       size=(orig_height, orig_width),
                                                       mode='bilinear')
        map_combined = map_combined[0, 0].cpu().numpy()  # shape: (H, W)

        # Save map
        defect_class = os.path.basename(os.path.dirname(path))
        if test_output_dir is not None:
            img_nm = os.path.splitext(os.path.basename(path))[0]
            save_dir = os.path.join(test_output_dir, defect_class)
            os.makedirs(save_dir, exist_ok=True)
            tifffile.imwrite(os.path.join(save_dir, img_nm + '.tiff'), map_combined)

        # compute image-level anomaly score
        y_true_image = 0 if defect_class == 'good' else 1
        y_score_image = np.max(map_combined)
        y_true.append(y_true_image)
        y_score.append(y_score_image)

    auc = roc_auc_score(y_true=y_true, y_score=y_score)
    return auc * 100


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



if __name__ == '__main__':
    main()
