"""
Feature Map Visualization Tool
모델의 각 레이어별 feature map을 시각화하고 저장합니다.
"""
import os
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import argparse
from torchvision import transforms
from core.pdn import *
from core.autoencoder import *
from core.maps import compute_local_N_global_maps, combine_anomaly_maps
from core.normalization import teacher_normalization
from tools.constants import OUT_CHANNELS


class FeatureMapExtractor:
    """모델의 각 레이어에서 feature map을 추출하는 클래스"""
    
    def __init__(self, model):
        self.model = model
        self.features = {}
        self.hooks = []
        
    def register_hooks(self):
        """각 레이어에 hook을 등록하여 feature map을 캡처"""
        layer_idx = 0
        
        def get_hook(name):
            def hook(module, input, output):
                self.features[name] = output.detach()
            return hook
        
        # Sequential 모델의 각 레이어에 hook 등록
        if isinstance(self.model, nn.Sequential):
            for idx, layer in enumerate(self.model):
                # Conv와 Pooling 레이어에만 hook 등록 (ReLU 제외)
                if isinstance(layer, (nn.Conv2d, nn.AvgPool2d, nn.MaxPool2d)):
                    layer_name = f"layer_{idx:02d}_{layer.__class__.__name__}"
                    hook = layer.register_forward_hook(get_hook(layer_name))
                    self.hooks.append(hook)
        
    def remove_hooks(self):
        """등록된 모든 hook 제거"""
        for hook in self.hooks:
            hook.remove()
        self.hooks = []
        
    def extract_features(self, image):
        """이미지를 모델에 통과시켜 feature map 추출"""
        self.features = {}
        with torch.no_grad():
            _ = self.model(image)
        return self.features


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
    # 이미지 로드
    image = Image.open(image_path).convert('RGB')
    original = image.copy()
    
    # 전처리 (EfficientAD와 동일한 전처리)
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    tensor = transform(image).unsqueeze(0)  # (1, 3, H, W)
    return tensor, original


def save_preprocessed_input(image_tensor, output_dir, image_name, patch_size=None):
    """
    전처리된 입력 이미지를 저장 (RGB + Grayscale + Patches)
    
    Args:
        image_tensor: 전처리된 이미지 텐서 (1, 3, H, W)
        output_dir: 저장 디렉토리
        image_name: 이미지 이름
        patch_size: 패치 크기 (None이면 패치 저장 안함)
    """
    # 입력 이미지 디렉토리 생성
    input_dir = os.path.join(output_dir, "input_preprocessed")
    os.makedirs(input_dir, exist_ok=True)
    
    # 텐서를 이미지로 변환 (정규화 역변환)
    img = image_tensor.squeeze(0).cpu()  # (3, H, W)
    
    # ImageNet 정규화 역변환
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    img = img * std + mean
    
    # 0-1 범위로 클리핑
    img = torch.clamp(img, 0, 1)
    
    # 각 채널 개별 저장
    for ch_idx, ch_name in enumerate(['R', 'G', 'B']):
        channel_data = img[ch_idx].numpy()
        channel_data = (channel_data * 255).astype(np.uint8)
        save_path = os.path.join(input_dir, f"{image_name}_input_ch{ch_idx}_{ch_name}.png")
        Image.fromarray(channel_data).save(save_path)
    
    # RGB 합성 이미지 저장
    img_np = img.permute(1, 2, 0).numpy()  # (H, W, 3)
    img_np = (img_np * 255).astype(np.uint8)
    save_path = os.path.join(input_dir, f"{image_name}_input_RGB.png")
    Image.fromarray(img_np).save(save_path)
    
    # Grayscale 이미지 저장
    gray = img.mean(dim=0).numpy()  # (H, W) - RGB 채널 평균
    gray = (gray * 255).astype(np.uint8)
    gray_path = os.path.join(input_dir, f"{image_name}_input_grayscale.png")
    Image.fromarray(gray).save(gray_path)
    
    print(f"\n전처리된 입력 이미지 저장: {input_dir}")
    print(f"  - RGB 채널 (R, G, B 개별)")
    print(f"  - RGB 합성")
    print(f"  - Grayscale")
    
    # Patch 저장 (grayscale 이미지에서)
    if patch_size is not None and patch_size > 0:
        save_grayscale_patches(gray, input_dir, image_name, patch_size)


def save_grayscale_patches(gray_image, output_dir, image_name, patch_size):
    """
    Grayscale 이미지를 지정된 크기의 패치로 크롭하여 저장
    
    Args:
        gray_image: Grayscale 이미지 (H, W), 값 범위 0-255
        output_dir: 저장 디렉토리
        image_name: 이미지 이름
        patch_size: 패치 크기 (e.g., 33, 51, 64)
    """
    h, w = gray_image.shape
    
    # 패치 디렉토리 생성
    patch_dir = os.path.join(output_dir, f"patches_{patch_size}x{patch_size}")
    os.makedirs(patch_dir, exist_ok=True)
    
    # 패치 수 계산 (스트라이드 = 패치 크기, 즉 겹치지 않는 패치)
    num_patches_h = h // patch_size
    num_patches_w = w // patch_size
    total_patches = num_patches_h * num_patches_w
    
    print(f"\nGrayscale 패치 저장 (크기: {patch_size}x{patch_size}):")
    print(f"  - 이미지 크기: {h}x{w}")
    print(f"  - 패치 수: {num_patches_h} x {num_patches_w} = {total_patches}개")
    
    patch_idx = 0
    for i in range(num_patches_h):
        for j in range(num_patches_w):
            # 패치 추출
            y_start = i * patch_size
            y_end = y_start + patch_size
            x_start = j * patch_size
            x_end = x_start + patch_size
            
            patch = gray_image[y_start:y_end, x_start:x_end]
            
            # 패치 저장
            save_path = os.path.join(patch_dir, f"{image_name}_patch_{patch_idx:04d}_pos({i},{j}).png")
            Image.fromarray(patch).save(save_path)
            patch_idx += 1
    
    print(f"  - 저장 완료: {patch_dir}")


def save_feature_maps(features, output_dir, image_name, max_channels=16):
    """
    각 레이어의 feature map을 이미지로 저장
    
    Args:
        features: 레이어별 feature map 딕셔너리
        output_dir: 저장할 기본 디렉토리
        image_name: 입력 이미지 이름
        max_channels: 저장할 최대 채널 수 (너무 많으면 시간/공간 소모)
    """
    print(f"\n저장 시작: {len(features)} 개 레이어")
    
    for layer_name, feature_map in features.items():
        # feature_map shape: (1, C, H, W)
        feature_map = feature_map.squeeze(0)  # (C, H, W)
        num_channels = feature_map.shape[0]
        
        # 레이어별 디렉토리 생성
        layer_dir = os.path.join(output_dir, layer_name)
        os.makedirs(layer_dir, exist_ok=True)
        
        print(f"  {layer_name}: {num_channels} 채널, {feature_map.shape[1]}x{feature_map.shape[2]} 크기")
        
        # 채널 수가 너무 많으면 일부만 저장
        channels_to_save = min(num_channels, max_channels)
        
        # 개별 채널 저장
        for ch_idx in range(channels_to_save):
            channel_data = feature_map[ch_idx].cpu().numpy()
            
            # 정규화 (0~255)
            channel_data = (channel_data - channel_data.min()) / (channel_data.max() - channel_data.min() + 1e-8)
            channel_data = (channel_data * 255).astype(np.uint8)
            
            # 저장
            save_path = os.path.join(layer_dir, f"{image_name}_ch{ch_idx:03d}.png")
            Image.fromarray(channel_data).save(save_path)
        
        # 전체 채널을 하나의 그리드 이미지로 저장
        save_channel_grid(feature_map, layer_dir, image_name, max_channels=channels_to_save)
        
        # 채널 평균 이미지 저장
        mean_feature = feature_map.mean(dim=0).cpu().numpy()
        mean_feature = (mean_feature - mean_feature.min()) / (mean_feature.max() - mean_feature.min() + 1e-8)
        mean_feature = (mean_feature * 255).astype(np.uint8)
        save_path = os.path.join(layer_dir, f"{image_name}_mean.png")
        Image.fromarray(mean_feature).save(save_path)


def save_channel_grid(feature_map, layer_dir, image_name, max_channels=16):
    """
    여러 채널을 하나의 그리드 이미지로 저장
    
    Args:
        feature_map: (C, H, W) 형태의 feature map
        layer_dir: 저장 디렉토리
        image_name: 이미지 이름
        max_channels: 그리드에 표시할 최대 채널 수
    """
    num_channels = min(feature_map.shape[0], max_channels)
    
    # 그리드 크기 계산 (정사각형에 가깝게)
    grid_size = int(np.ceil(np.sqrt(num_channels)))
    
    fig, axes = plt.subplots(grid_size, grid_size, figsize=(grid_size * 2, grid_size * 2))
    
    if grid_size == 1:
        axes = np.array([[axes]])
    elif len(axes.shape) == 1:
        axes = axes.reshape(-1, 1)
    
    for idx in range(grid_size * grid_size):
        row = idx // grid_size
        col = idx % grid_size
        ax = axes[row, col]
        
        if idx < num_channels:
            channel_data = feature_map[idx].cpu().numpy()
            ax.imshow(channel_data, cmap='viridis')
            ax.set_title(f'Ch {idx}', fontsize=8)
        else:
            ax.axis('off')
        
        ax.set_xticks([])
        ax.set_yticks([])
    
    plt.tight_layout()
    save_path = os.path.join(layer_dir, f"{image_name}_grid.png")
    plt.savefig(save_path, dpi=100, bbox_inches='tight')
    plt.close()


def _save_tensor_feature_maps(tensor, out_dir, prefix, image_name, max_channels=16, cmap='viridis'):
    """Save per-channel images and mean map for a tensor feature map.

    tensor: torch.Tensor with shape (1, C, H, W) or (C, H, W)
    """
    import matplotlib.pyplot as plt
    import numpy as np
    if tensor.dim() == 4:
        tensor = tensor.squeeze(0)
    C, H, W = tensor.shape
    os.makedirs(out_dir, exist_ok=True)
    channels_to_save = min(C, max_channels)
    for ch in range(channels_to_save):
        arr = tensor[ch].cpu().numpy()
        arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8)
        save_path = os.path.join(out_dir, f"{image_name}_{prefix}_ch{ch:03d}.png")
        plt.imsave(save_path, arr, cmap=cmap)
    # mean map
    mean_map = tensor.mean(dim=0).cpu().numpy()
    mean_map = (mean_map - mean_map.min()) / (mean_map.max() - mean_map.min() + 1e-8)
    save_mean = os.path.join(out_dir, f"{image_name}_{prefix}_mean.png")
    plt.imsave(save_mean, mean_map, cmap=cmap)


def _save_maps_jet(local_map, global_map, combined_map, out_dir, image_name):
    """Save local/global/combined anomaly maps using the jet colormap."""
    import matplotlib.pyplot as plt
    os.makedirs(out_dir, exist_ok=True)
    def _norm_to_uint8(t):
        a = t.squeeze().cpu().numpy()
        a = (a - a.min()) / (a.max() - a.min() + 1e-8)
        return a

    lm = _norm_to_uint8(local_map)
    gm = _norm_to_uint8(global_map)
    cm = _norm_to_uint8(combined_map)

    plt.imsave(os.path.join(out_dir, f"{image_name}_local_map_jet.png"), lm, cmap='jet')
    plt.imsave(os.path.join(out_dir, f"{image_name}_global_map_jet.png"), gm, cmap='jet')
    plt.imsave(os.path.join(out_dir, f"{image_name}_combined_map_jet.png"), cm, cmap='jet')


def save_model_outputs_and_maps(image_path, model_name='3x3rf51', teacher_ckpt=None, student_ckpt=None, ae_ckpt=None,
                                output_dir='feature_maps_output', max_channels=16, device='cpu', map_size='input'):
    """Load models (teacher, student, autoencoder) with optional checkpoints, run image, and save feature maps and anomaly maps.

    - Saves teacher feature maps, student[:OUT_CHANNELS], student[OUT_CHANNELS:], autoencoder maps.
    - Computes local/global maps and combined map and saves them with jet colormap.
    - map_size: 'input' (256x256) or 'original' (original image size)
    """
    import torch
    # helper: robust checkpoint loading (state_dict or full model)
    def _load_ckpt(model, ckpt_path, name):
        if not ckpt_path or not os.path.exists(ckpt_path):
            return model
        obj = torch.load(ckpt_path, map_location=device, weights_only=False)
        # case 1: pure state_dict
        if isinstance(obj, dict) and all(isinstance(k, str) for k in obj.keys()) and any(k.startswith('0') or '.' in k for k in obj.keys()):
            model.load_state_dict(obj)
            return model
        # case 2: nn.Module (full model saved)
        import torch.nn as nn
        if isinstance(obj, nn.Module):
            return obj
        # case 3: dict wrapper containing state_dict
        if isinstance(obj, dict) and 'state_dict' in obj:
            model.load_state_dict(obj['state_dict'])
            return model
        raise TypeError(f"Unsupported checkpoint format for {name}: {type(obj)}")

    # prepare models
    T = get_model(model_name=model_name, model_type='teacher')
    S = get_model(model_name=model_name, model_type='student')
    AE = get_model(model_name=model_name, model_type='autoencoder')

    T = _load_ckpt(T, teacher_ckpt, 'teacher')
    S = _load_ckpt(S, student_ckpt, 'student')
    AE = _load_ckpt(AE, ae_ckpt, 'autoencoder')

    T.eval(); S.eval(); AE.eval()
    if device.startswith('cuda') and torch.cuda.is_available():
        T.to(device); S.to(device); AE.to(device)

    # load and preprocess image
    tensor, original = load_and_preprocess_image(image_path)
    img_name = os.path.splitext(os.path.basename(image_path))[0]
    # target size: model 입력 크기 (전처리 후 텐서의 H, W)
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
    if map_size == 'original':
        target_h, target_w = orig_h, orig_w
    else:  # 'input'
        target_h, target_w = input_h, input_w
    
    def _resize_to_target(x):
        return torch.nn.functional.interpolate(x, size=(target_h, target_w), mode='bilinear', align_corners=False)

    # compute simple channel-wise teacher mean/std from this single image (visualization use)
    T_mean = t_out.mean(dim=[0,2,3])[None, :, None, None]
    T_std = t_out.std(dim=[0,2,3], unbiased=False)[None, :, None, None]
    # avoid zero std
    T_std = torch.clamp(T_std, min=1e-6)

    # save feature maps (grayscale/viridis)
    teacher_dir = os.path.join(output_dir, 'teacher')
    student_st_dir = os.path.join(output_dir, 'student_st')
    student_ae_dir = os.path.join(output_dir, 'student_ae')
    ae_dir = os.path.join(output_dir, 'autoencoder')

    t_out_resized = _resize_to_target(t_out)
    _save_tensor_feature_maps(t_out_resized, teacher_dir, 'teacher', img_name, max_channels=max_channels, cmap='gray')
    # student split
    out_ch = s_out.shape[1] // 2
    s_st = s_out[:, :out_ch]
    s_ae = s_out[:, out_ch:]
    s_st_resized = _resize_to_target(s_st)
    s_ae_resized = _resize_to_target(s_ae)
    ae_out_resized = _resize_to_target(ae_out)
    _save_tensor_feature_maps(s_st_resized, student_st_dir, 'student_st', img_name, max_channels=max_channels, cmap='gray')
    _save_tensor_feature_maps(s_ae_resized, student_ae_dir, 'student_ae', img_name, max_channels=max_channels, cmap='gray')
    _save_tensor_feature_maps(ae_out_resized, ae_dir, 'autoencoder', img_name, max_channels=max_channels, cmap='gray')

    # compute local/global maps and combine
    local_map, global_map = compute_local_N_global_maps(tensor, T, S, AE, T_mean, T_std)

    # compute quantiles from the maps (single image case — safe fallback)
    q_st_a = torch.quantile(local_map, q=0.9)
    q_st_b = torch.quantile(local_map, q=0.995)
    q_ae_a = torch.quantile(global_map, q=0.9)
    q_ae_b = torch.quantile(global_map, q=0.995)

    combined_map = combine_anomaly_maps(local_map, global_map, q_st_a, q_st_b, q_ae_a, q_ae_b)

    # resize maps to target size before saving
    local_map_resized = _resize_to_target(local_map)
    global_map_resized = _resize_to_target(global_map)
    combined_map_resized = _resize_to_target(combined_map)

    maps_dir = os.path.join(output_dir, 'maps')
    _save_maps_jet(local_map_resized, global_map_resized, combined_map_resized, maps_dir, img_name)

    print(f"Saved feature maps and anomaly maps to {output_dir}")
    return {
        'teacher_out': t_out,
        'student_st': s_st,
        'student_ae': s_ae,
        'autoencoder_out': ae_out,
        'local_map': local_map,
        'global_map': global_map,
        'combined_map': combined_map
    }


def create_summary_visualization(features, output_dir, image_name, original_image):
    """
    전체 레이어의 요약 시각화 생성
    
    Args:
        features: 레이어별 feature map 딕셔너리
        output_dir: 저장 디렉토리
        image_name: 이미지 이름
        original_image: 원본 이미지
    """
    num_layers = len(features)
    fig, axes = plt.subplots(1, num_layers + 1, figsize=(3 * (num_layers + 1), 3))
    
    # 원본 이미지 표시
    axes[0].imshow(original_image)
    axes[0].set_title('Input Image', fontsize=10)
    axes[0].axis('off')
    
    # 각 레이어의 평균 feature map 표시
    for idx, (layer_name, feature_map) in enumerate(features.items()):
        # 채널 평균
        mean_feature = feature_map.squeeze(0).mean(dim=0).cpu().numpy()
        
        ax = axes[idx + 1]
        im = ax.imshow(mean_feature, cmap='viridis')
        ax.set_title(f'{layer_name}\n{feature_map.shape[1]}×{feature_map.shape[2]}', 
                    fontsize=8)
        ax.axis('off')
        
        # 컬러바 추가
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    
    plt.tight_layout()
    save_path = os.path.join(output_dir, f"{image_name}_summary.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\n요약 이미지 저장: {save_path}")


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


def visualize_feature_maps(image_path, model_name='3x3rf51', model_type='teacher',
                          output_dir='feature_maps_output', max_channels=16, patch_size=None):
    """
    이미지의 feature map을 추출하고 시각화
    
    Args:
        image_path: 입력 이미지 경로
        model_name: 모델 이름
        model_type: 모델 타입 ('teacher', 'student', 'autoencoder')
        output_dir: 저장 디렉토리
        max_channels: 저장할 최대 채널 수
    """
    print(f"{'='*70}")
    print(f"Feature Map Visualization")
    print(f"{'='*70}")
    print(f"Image: {image_path}")
    print(f"Model: {model_name} ({model_type})")
    print(f"Output: {output_dir}")
    print(f"{'='*70}")
    
    # 모델 로드
    model = get_model(model_name, model_type)
    
    # 이미지 로드 및 전처리
    image_tensor, original_image = load_and_preprocess_image(image_path)
    
    # Feature map extractor 생성
    extractor = FeatureMapExtractor(model)
    extractor.register_hooks()
    
    # Feature map 추출
    features = extractor.extract_features(image_tensor)
    
    # Hook 제거
    extractor.remove_hooks()
    
    # 출력 디렉토리 생성
    os.makedirs(output_dir, exist_ok=True)
    
    # 이미지 이름 추출
    image_name = os.path.splitext(os.path.basename(image_path))[0]
    
    # 전처리된 입력 이미지 저장
    save_preprocessed_input(image_tensor, output_dir, image_name, patch_size=patch_size)
    
    # Feature map 저장
    save_feature_maps(features, output_dir, image_name, max_channels=max_channels)
    
    # 요약 시각화 생성
    create_summary_visualization(features, output_dir, image_name, original_image)
    
    print(f"\n{'='*70}")
    print(f"완료! 저장 위치: {output_dir}")
    print(f"{'='*70}")
    
    # 레이어별 통계 출력
    print("\n레이어별 통계:")
    print(f"{'Layer':<30} {'Shape':<20} {'Min':<10} {'Max':<10} {'Mean':<10}")
    print("-" * 80)
    for layer_name, feature_map in features.items():
        shape = tuple(feature_map.shape)
        min_val = feature_map.min().item()
        max_val = feature_map.max().item()
        mean_val = feature_map.mean().item()
        print(f"{layer_name:<30} {str(shape):<20} {min_val:<10.4f} {max_val:<10.4f} {mean_val:<10.4f}")


def main():
    parser = argparse.ArgumentParser(description='Visualize feature maps of PDN models')
    parser.add_argument('-i', '--image', type=str, required=True,
                       help='Input image path')
    parser.add_argument('-m', '--model', type=str, default='3x3rf39',
                       choices=['small', 'medium', '3x3rf27', '3x3rf31', '3x3rf35',
                               '3x3rf39', '3x3rf43', '3x3rf51', '3x3rf59'],
                       help='Model name')
    parser.add_argument('-t', '--type', type=str, default='teacher',
                       choices=['teacher', 'student', 'autoencoder'],
                       help='Model type')
    parser.add_argument('-o', '--output', type=str, default='feature_maps_output',
                       help='Output directory')
    parser.add_argument('--max_channels', type=int, default=16,
                       help='Maximum number of channels to save per layer')
    parser.add_argument('--patch_size', type=int, default=None,
                       help='Patch size for grayscale input image (e.g., 33, 51, 64)')
    parser.add_argument('--teacher_ckpt', type=str, default=None,
                       help='Optional teacher checkpoint path (.pth) to load')
    parser.add_argument('--student_ckpt', type=str, default=None,
                       help='Optional student checkpoint path (.pth) to load')
    parser.add_argument('--ae_ckpt', type=str, default=None,
                       help='Optional autoencoder checkpoint path (.pth) to load')
    parser.add_argument('--save_maps', action='store_true',
                       help='If set, compute and save model outputs and anomaly maps (jet colormap)')
    parser.add_argument('--map_size', type=str, default='input', choices=['input', 'original'],
                       help='Size for saving anomaly maps: "input" (256x256 model input) or "original" (original image size)')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.image):
        print(f"Error: Image file not found: {args.image}")
        return
    
    visualize_feature_maps(
        image_path=args.image,
        model_name=args.model,
        model_type=args.type,
        output_dir=args.output,
        max_channels=args.max_channels,
        patch_size=args.patch_size
    )

    # Optional: save model outputs and maps using provided checkpoints
    if args.save_maps or args.teacher_ckpt or args.student_ckpt or args.ae_ckpt:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        save_model_outputs_and_maps(
            image_path=args.image,
            model_name=args.model,
            teacher_ckpt=args.teacher_ckpt,
            student_ckpt=args.student_ckpt,
            ae_ckpt=args.ae_ckpt,
            output_dir=args.output,
            max_channels=min(64, args.max_channels),
            device=device,
            map_size=args.map_size
        )


if __name__ == '__main__':
    main()
