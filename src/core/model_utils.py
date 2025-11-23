"""
모델 관련 유틸리티 함수들
"""
import torch
from core.teacher import *
from core.autoencoder import *
from tools.constants import OUT_CHANNELS


def set_model_modes(teacher: torch.nn.Module, student: torch.nn.Module, autoencoder: torch.nn.Module, mode='train') -> None:
    """
    EfficientAD 모델들의 훈련/평가 모드를 일괄 설정
    
    Args:
        teacher: Teacher 모델 (항상 eval 모드)
        student: Student 모델
        autoencoder: Autoencoder 모델
        mode: 'train' 또는 'eval'
            - 'train': teacher=eval, student=train, autoencoder=train
            - 'eval': teacher=eval, student=eval, autoencoder=eval
    """
    teacher.eval()  # Teacher는 항상 eval 모드 (frozen)
    
    if mode == 'train':
        student.train()
        autoencoder.train()
    elif mode == 'eval':
        student.eval()
        autoencoder.eval()
    else:
        raise ValueError(f"지원하지 않는 모드: {mode}. 'train' 또는 'eval'을 사용해주세요.")

def set_PDN(model_size: str, latency_test: bool = False):
    if model_size == 'small':
        teacher = get_pdn_small(OUT_CHANNELS, padding=not(latency_test))
        student = get_pdn_small(2 * OUT_CHANNELS, padding=not(latency_test))
        weights_path = 'models/teacher_small.pth'
    elif model_size == 'small_256':
        teacher = get_pdn_small(OUT_CHANNELS, padding=not(latency_test))
        student = get_pdn_small(2 * OUT_CHANNELS, padding=not(latency_test))
        weights_path = 'models/teacher_small_256.pth'
    elif model_size == 'medium':
        teacher = get_pdn_medium(OUT_CHANNELS, padding=not(latency_test))
        student = get_pdn_medium(2 * OUT_CHANNELS, padding=not(latency_test))
        weights_path = 'models/teacher_medium.pth'
    elif model_size == 'medium_256':
        teacher = get_pdn_medium(OUT_CHANNELS, padding=not(latency_test))
        student = get_pdn_medium(2 * OUT_CHANNELS, padding=not(latency_test))
        weights_path = 'models/teacher_medium_256.pth'
    elif model_size == 'conv3x3_rf27':
        teacher = get_pdn_full_conv3x3_rf27(OUT_CHANNELS)
        student = get_pdn_full_conv3x3_rf27(2 * OUT_CHANNELS)
        weights_path = 'models/teacher_conv3x3_rf27_384.pth'
    elif model_size == 'conv3x3_rf31':
        teacher = get_pdn_full_conv3x3_rf31(OUT_CHANNELS)
        student = get_pdn_full_conv3x3_rf31(2 * OUT_CHANNELS)
        weights_path = 'models/teacher_conv3x3_rf31_384.pth'
    elif model_size == 'conv3x3_rf35':
        teacher = get_pdn_full_conv3x3_rf35(OUT_CHANNELS)
        student = get_pdn_full_conv3x3_rf35(2 * OUT_CHANNELS)
        weights_path = 'models/teacher_conv3x3_rf35_384.pth'
    elif model_size == 'conv3x3_rf39':
        teacher = get_pdn_full_conv3x3_rf39(OUT_CHANNELS)
        student = get_pdn_full_conv3x3_rf39(2 * OUT_CHANNELS)
        weights_path = 'models/teacher_conv3x3_rf39_384.pth'
    elif model_size == 'conv3x3_rf43':
        teacher = get_pdn_full_conv3x3_rf43(OUT_CHANNELS)
        student = get_pdn_full_conv3x3_rf43(2 * OUT_CHANNELS)
        weights_path = 'models/teacher_conv3x3_rf43_384.pth'
    elif model_size == 'conv3x3_rf43_2':
        teacher = get_pdn_full_conv3x3_rf43_2(OUT_CHANNELS)
        student = get_pdn_full_conv3x3_rf43_2(2 * OUT_CHANNELS)
        weights_path = 'models/teacher_conv3x3_rf43_2_384.pth'
    elif model_size == 'conv3x3_rf51':
        teacher = get_pdn_full_conv3x3_rf51(OUT_CHANNELS)
        student = get_pdn_full_conv3x3_rf51(2 * OUT_CHANNELS)
        weights_path = 'models/teacher_conv3x3_rf51_384.pth'
    elif model_size == 'conv3x3_rf59':
        teacher = get_pdn_full_conv3x3_rf59(OUT_CHANNELS)
        student = get_pdn_full_conv3x3_rf59(2 * OUT_CHANNELS)
        weights_path = 'models/teacher_conv3x3_rf59_384.pth'
    elif model_size == 'conv3x3_rf27_256':
        teacher = get_pdn_full_conv3x3_rf27(OUT_CHANNELS)
        student = get_pdn_full_conv3x3_rf27(2 * OUT_CHANNELS)
        weights_path = 'models/teacher_conv3x3_rf27_256.pth'
    elif model_size == 'conv3x3_rf31_256':
        teacher = get_pdn_full_conv3x3_rf31(OUT_CHANNELS)
        student = get_pdn_full_conv3x3_rf31(2 * OUT_CHANNELS)
        weights_path = 'models/teacher_conv3x3_rf31_256.pth'
    elif model_size == 'conv3x3_rf35_256':
        teacher = get_pdn_full_conv3x3_rf35(OUT_CHANNELS)
        student = get_pdn_full_conv3x3_rf35(2 * OUT_CHANNELS)
        weights_path = 'models/teacher_conv3x3_rf35_256.pth'
    elif model_size == 'conv3x3_rf39_256':
        teacher = get_pdn_full_conv3x3_rf39(OUT_CHANNELS)
        student = get_pdn_full_conv3x3_rf39(2 * OUT_CHANNELS)
        weights_path = 'models/teacher_conv3x3_rf39_256.pth'
    elif model_size == 'conv3x3_rf43_256':
        teacher = get_pdn_full_conv3x3_rf43(OUT_CHANNELS)
        student = get_pdn_full_conv3x3_rf43(2 * OUT_CHANNELS)
        weights_path = 'models/teacher_conv3x3_rf43_256.pth'
    elif model_size == 'conv3x3_rf43_2_256':
        teacher = get_pdn_full_conv3x3_rf43_2(OUT_CHANNELS)
        student = get_pdn_full_conv3x3_rf43_2(2 * OUT_CHANNELS)
        weights_path = 'models/teacher_conv3x3_rf43_2_256.pth'
    elif model_size == 'conv3x3_rf51_256':
        teacher = get_pdn_full_conv3x3_rf51(OUT_CHANNELS)
        student = get_pdn_full_conv3x3_rf51(2 * OUT_CHANNELS)
        weights_path = 'models/teacher_conv3x3_rf51_256.pth'
    elif model_size == 'conv3x3_rf59_256':
        teacher = get_pdn_full_conv3x3_rf59(OUT_CHANNELS)
        student = get_pdn_full_conv3x3_rf59(2 * OUT_CHANNELS)
        weights_path = 'models/teacher_conv3x3_rf59_256.pth'
    else:
        raise Exception(f"Unsupported model_size: {model_size}")
    
    return teacher, student, weights_path

def set_AutoEncoder(ae_type: str, latency_test: bool = False):
    if ae_type == 'original':
        autoencoder = get_autoencoder(OUT_CHANNELS, latency_test=latency_test)
    elif ae_type == 'transpose':
        autoencoder = get_autoencoder_transpose(OUT_CHANNELS, latency_test=latency_test)
    elif ae_type == '6down6up':
        autoencoder = get_autoencoder_6down6up(OUT_CHANNELS, latency_test=latency_test)
    elif ae_type == '7to7':
        autoencoder = get_autoencoder_7down7up(OUT_CHANNELS, latency_test=latency_test)
    else:
        raise Exception(f"Unsupported ae_type: {ae_type}")

    return autoencoder