"""
Anomaly Map Visualization Tool
Teacher, Student, Autoencoder 모델의 가중치를 로드하여 anomaly map을 생성하고 jet colormap으로 저장합니다.
"""
import os
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms
from core.pdn import *
from core.autoencoder import *
from core.maps import compute_local_N_global_maps, combine_anomaly_maps
from tools.constants import OUT_CHANNELS


def load_and_preprocess_image(image_path, image_size=256):
    """
    이미지를 로드하고 전처리
    
    Args:
        image_path: 입력 이미지 경로
        image_size: 리사이즈할 크기
    
    Returns:
        tensor: 전처리된 이미지 텐서 (1, 3, H, W)
        original: 원본 PIL 이미지
    """
    image = Image.open(image_path).convert('RGB')
    original = image.copy()
    
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    tensor = transform(image).unsqueeze(0)  # (1, 3, H, W)
    return tensor, original


def _save_maps_jet(local_map, global_map, combined_map, out_dir, image_name):
    """Save local/global/combined anomaly maps using the jet colormap.
    
    Args:
        local_map: local anomaly map tensor
        global_map: global anomaly map tensor
        combined_map: combined anomaly map tensor
        out_dir: 저장 디렉토리
        image_name: 이미지 이름 (확장자 제외)
    """
    os.makedirs(out_dir, exist_ok=True)
    def _norm_to_uint8(t):
        a = t.squeeze().cpu().numpy()
        a = (a - a.min()) / (a.max() - a.min() + 1e-8)
        return a

    lm = _norm_to_uint8(local_map)
    gm = _norm_to_uint8(global_map)
    cm = _norm_to_uint8(combined_map)

    plt.imsave(os.path.join(out_dir, f"{image_name}_local.png"), lm, cmap='jet')
    plt.imsave(os.path.join(out_dir, f"{image_name}_global.png"), gm, cmap='jet')
    plt.imsave(os.path.join(out_dir, f"{image_name}_combined.png"), cm, cmap='jet')


def get_model(model_name='3x3rf51', model_type='teacher'):
    """
    모델 생성
    
    Args:
        model_name: 모델 이름
        model_type: 'teacher', 'student', 'autoencoder'
    
    Returns:
        model: PyTorch 모델
    """
    if model_type in ['teacher', 'student']:
        out_channels = OUT_CHANNELS if model_type == 'teacher' else 2 * OUT_CHANNELS
        
        if model_name == 'small':
            model = get_pdn_small(out_channels, padding=False)
        elif model_name == 'medium':
            model = get_pdn_medium(out_channels, padding=False)
        elif model_name == '3x3rf27':
            model = get_pdn_3x3rf27(out_channels)
        elif model_name == '3x3rf31':
            model = get_pdn_3x3rf31(out_channels)
        elif model_name == '3x3rf35':
            model = get_pdn_3x3rf35(out_channels)
        elif model_name == '3x3rf39':
            model = get_pdn_3x3rf39(out_channels)
        elif model_name == '3x3rf43':
            model = get_pdn_3x3rf43(out_channels)
        elif model_name == '3x3rf51':
            model = get_pdn_3x3rf51(out_channels)
        elif model_name == '3x3rf59':
            model = get_pdn_3x3rf59(out_channels)
        else:
            raise ValueError(f"Unknown model: {model_name}")
            
    elif model_type == 'autoencoder':
        model = get_autoencoder(OUT_CHANNELS)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")
    
    model.eval()
    return model


def process_single_image(image_path, output_path, T, S, AE, T_mean, T_std, device, map_size_mode):
    """단일 이미지에 대해 anomaly map을 생성하고 저장합니다.
    
    Args:
        image_path: 입력 이미지 경로
        output_path: 출력 이미지 경로 (확장자 제외)
        T, S, AE: 로드된 모델들
        T_mean, T_std: Teacher 정규화 파라미터
        device: 디바이스
        map_size_mode: 'input' or 'original'
    """
    # load and preprocess image
    tensor, original = load_and_preprocess_image(image_path)
    _, _, input_h, input_w = tensor.shape
    orig_w, orig_h = original.size
    
    if device.startswith('cuda') and torch.cuda.is_available():
        tensor = tensor.to(device)

    # forward passes
    with torch.no_grad():
        t_out = T(tensor)
        s_out = S(tensor)
        ae_out = AE(tensor)

    # resize helper based on map_size choice
    if map_size_mode == 'original':
        target_h, target_w = orig_h, orig_w
    else:  # 'input'
        target_h, target_w = input_h, input_w
    
    def _resize_to_target(x):
        return torch.nn.functional.interpolate(x, size=(target_h, target_w), mode='bilinear', align_corners=False)

    # compute local/global maps and combine
    local_map, global_map = compute_local_N_global_maps(tensor, T, S, AE, T_mean, T_std)

    # compute quantiles from the maps
    q_st_a = torch.quantile(local_map, q=0.9)
    q_st_b = torch.quantile(local_map, q=0.995)
    q_ae_a = torch.quantile(global_map, q=0.9)
    q_ae_b = torch.quantile(global_map, q=0.995)

    combined_map = combine_anomaly_maps(local_map, global_map, q_st_a, q_st_b, q_ae_a, q_ae_b)

    # resize maps to target size before saving
    local_map_resized = _resize_to_target(local_map)
    global_map_resized = _resize_to_target(global_map)
    combined_map_resized = _resize_to_target(combined_map)

    # save anomaly maps
    output_dir = os.path.dirname(output_path)
    image_name = os.path.basename(output_path)
    _save_maps_jet(local_map_resized, global_map_resized, combined_map_resized, output_dir, image_name)


def save_anomaly_maps(image_path, model_name='3x3rf51', teacher_ckpt=None, student_ckpt=None, ae_ckpt=None,
                      output_dir='anomaly_maps_output', device='cpu', map_size='input'):
    """Teacher, Student, Autoencoder 가중치를 로드하여 anomaly map을 생성하고 저장합니다.

    Args:
        image_path: 입력 이미지 경로 또는 데이터셋 디렉토리 경로
        model_name: 모델 이름 (small, medium, 3x3rf39, 3x3rf51 등)
        teacher_ckpt: teacher 체크포인트 경로 (필수)
        student_ckpt: student 체크포인트 경로 (필수)
        ae_ckpt: autoencoder 체크포인트 경로 (필수)
        output_dir: 저장 디렉토리
        device: 'cpu' or 'cuda'
        map_size: 'input' (256x256) or 'original' (원본 이미지 크기)
        
    Returns:
        dict: 결과 딕셔너리
    """
    print(f"{'='*70}")
    print(f"Anomaly Map Visualization")
    print(f"{'='*70}")
    print(f"Input: {image_path}")
    print(f"Model: {model_name}")
    print(f"Device: {device}")
    print(f"Output: {output_dir}")
    print(f"{'='*70}")
    
    # helper: robust checkpoint loading (state_dict or full model)
    def _load_ckpt(model, ckpt_path, name):
        if not ckpt_path or not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"{name} checkpoint not found: {ckpt_path}")
        print(f"Loading {name} from {ckpt_path}")
        obj = torch.load(ckpt_path, map_location=device, weights_only=False)
        # case 1: pure state_dict
        if isinstance(obj, dict) and all(isinstance(k, str) for k in obj.keys()) and any(k.startswith('0') or '.' in k for k in obj.keys()):
            model.load_state_dict(obj)
            return model
        # case 2: nn.Module (full model saved)
        if isinstance(obj, nn.Module):
            return obj
        # case 3: dict wrapper containing state_dict
        if isinstance(obj, dict) and 'state_dict' in obj:
            model.load_state_dict(obj['state_dict'])
            return model
        raise TypeError(f"Unsupported checkpoint format for {name}: {type(obj)}")

    # prepare models
    print("\n모델 생성 및 로드 중...")
    T = get_model(model_name=model_name, model_type='teacher')
    S = get_model(model_name=model_name, model_type='student')
    AE = get_model(model_name=model_name, model_type='autoencoder')

    # load checkpoints
    T = _load_ckpt(T, teacher_ckpt, 'teacher')
    S = _load_ckpt(S, student_ckpt, 'student')
    AE = _load_ckpt(AE, ae_ckpt, 'autoencoder')

    T.eval(); S.eval(); AE.eval()
    if device.startswith('cuda') and torch.cuda.is_available():
        T.to(device); S.to(device); AE.to(device)

    # Compute teacher normalization parameters (using a sample image or default)
    # For simplicity, we'll compute it from the first image
    print("\nTeacher 정규화 파라미터 계산 중...")
    
    # Check if input is directory or file
    if os.path.isdir(image_path):
        # Dataset directory mode
        print(f"\n데이터셋 디렉토리 모드")
        image_extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff'}
        image_files = []
        
        # Collect all image files recursively, excluding ground_truth directories
        for root, dirs, files in os.walk(image_path):
            # Skip ground_truth directories
            if 'ground_truth' in root.split(os.sep):
                continue
            
            for file in files:
                if os.path.splitext(file)[1].lower() in image_extensions:
                    full_path = os.path.join(root, file)
                    # Calculate relative path from input directory
                    rel_path = os.path.relpath(full_path, image_path)
                    image_files.append((full_path, rel_path))
        
        if not image_files:
            print(f"Error: No images found in {image_path}")
            return {}
        
        print(f"찾은 이미지: {len(image_files)}개")
        
        # Compute teacher normalization from first image
        first_img_path, _ = image_files[0]
        tensor_sample, _ = load_and_preprocess_image(first_img_path)
        if device.startswith('cuda') and torch.cuda.is_available():
            tensor_sample = tensor_sample.to(device)
        with torch.no_grad():
            t_out_sample = T(tensor_sample)
        T_mean = t_out_sample.mean(dim=[0,2,3])[None, :, None, None]
        T_std = t_out_sample.std(dim=[0,2,3], unbiased=False)[None, :, None, None]
        T_std = torch.clamp(T_std, min=1e-6)
        
        # Process all images
        print(f"\n이미지 처리 시작...")
        for idx, (img_path, rel_path) in enumerate(image_files, 1):
            # Construct output path maintaining directory structure
            output_subdir = os.path.join(output_dir, os.path.dirname(rel_path))
            img_basename = os.path.splitext(os.path.basename(img_path))[0]
            output_path = os.path.join(output_subdir, img_basename)
            
            print(f"[{idx}/{len(image_files)}] 처리 중: {rel_path}")
            try:
                process_single_image(img_path, output_path, T, S, AE, T_mean, T_std, device, map_size)
            except Exception as e:
                print(f"  ⚠ 에러 발생: {e}")
                continue
        
        print(f"\n{'='*70}")
        print(f"완료! 총 {len(image_files)}개 이미지 처리")
        print(f"저장 위치: {output_dir}")
        print(f"{'='*70}")
        
        return {'processed': len(image_files)}
    
    else:
        # Single image mode
        print(f"\n단일 이미지 모드")
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        tensor, original = load_and_preprocess_image(image_path)
        img_name = os.path.splitext(os.path.basename(image_path))[0]
        _, _, input_h, input_w = tensor.shape
        orig_w, orig_h = original.size
        print(f"  원본 이미지 크기: {orig_w}x{orig_h}")
        print(f"  모델 입력 크기: {input_w}x{input_h}")
        
        if device.startswith('cuda') and torch.cuda.is_available():
            tensor = tensor.to(device)

        # forward passes
        print(f"\n모델 실행 중...")
        with torch.no_grad():
            t_out = T(tensor)
            s_out = S(tensor)
            ae_out = AE(tensor)
        print(f"  Teacher output: {t_out.shape}")
        print(f"  Student output: {s_out.shape}")
        print(f"  Autoencoder output: {ae_out.shape}")

        # compute teacher mean/std
        T_mean = t_out.mean(dim=[0,2,3])[None, :, None, None]
        T_std = t_out.std(dim=[0,2,3], unbiased=False)[None, :, None, None]
        T_std = torch.clamp(T_std, min=1e-6)

        # Process single image
        output_path = os.path.join(output_dir, img_name)
        process_single_image(image_path, output_path, T, S, AE, T_mean, T_std, device, map_size)

        print(f"\n{'='*70}")
        print(f"완료! 저장 위치: {output_dir}")
        print(f"{'='*70}")
        
        return {'processed': 1}


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Visualize anomaly maps from EfficientAD models')
    parser.add_argument('-i', '--image', type=str, required=True,
                       help='Input image path or dataset directory path')
    parser.add_argument('-m', '--model', type=str, default='3x3rf51',
                       choices=['small', 'medium', '3x3rf27', '3x3rf31', '3x3rf35',
                               '3x3rf39', '3x3rf43', '3x3rf51', '3x3rf59'],
                       help='Model name')
    parser.add_argument('-o', '--output', type=str, default='anomaly_maps_output',
                       help='Output directory')
    parser.add_argument('--teacher_ckpt', type=str, required=True,
                       help='Teacher checkpoint path (.pth)')
    parser.add_argument('--student_ckpt', type=str, required=True,
                       help='Student checkpoint path (.pth)')
    parser.add_argument('--ae_ckpt', type=str, required=True,
                       help='Autoencoder checkpoint path (.pth)')
    parser.add_argument('--map_size', type=str, default='input', choices=['input', 'original'],
                       help='Size for saving anomaly maps: "input" (256x256) or "original" (original image size)')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                       help='Device to use (cpu or cuda)')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.image):
        print(f"Error: Path not found: {args.image}")
        return
    
    save_anomaly_maps(
        image_path=args.image,
        model_name=args.model,
        teacher_ckpt=args.teacher_ckpt,
        student_ckpt=args.student_ckpt,
        ae_ckpt=args.ae_ckpt,
        output_dir=args.output,
        device=args.device,
        map_size=args.map_size
    )


if __name__ == '__main__':
    main()
