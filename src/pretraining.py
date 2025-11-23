import torchvision  # PyTorch의 컴퓨터 비전 라이브러리
import argparse # 명령줄 인자 파싱 라이브러리
import os   # 운영체제 인터페이스 라이브러리
import random   # 난수 생성 라이브러리
import copy # 객체 복사 라이브러리
import torch.nn.functional as F # PyTorch의 함수형 API
import numpy as np  
import torch
from torch.utils.data import DataLoader # 데이터 로딩 유틸리티
from torchvision.models import Wide_ResNet101_2_Weights # 사전 훈련된 가중치
from tqdm import tqdm   # 진행률 표시줄 라이브러리
from core.teacher import *
from tools.dataset_utils import ImageFolderWithoutTarget, InfiniteDataloader
from tools.gpu_utils import setup_gpu_device, is_cuda_device
from tools.constants import SEED, OUT_CHANNELS
from core.normalization import feature_normalization
from core.image_transforms import get_pretraining_transform


def get_argparse():
    """
    학습 설정 argument parser
    1) --output_folder: 학습된 모델 저장 폴더 (default: 'output/pretraining/1/')
    """
    parser = argparse.ArgumentParser(prog='ProgramName', description='What the program does', epilog='Text at the bottom of help')
    parser.add_argument('-o', '--output_folder', default='output/pretraining/1/')
    parser.add_argument('--imagenet_train_path', default='/data/Datasets/ILSVRC2012/ILSVRC2012_img_train', help='Path to ImageNet training images')
    parser.add_argument('--model_size', default='small', help='PDN model size to train')
    parser.add_argument('--train_steps', type=int, default=60000, help='Number of training steps for PDN')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size for training')
    parser.add_argument('--gpu', type=int, default=None, help='Preferred GPU ID. If not specified or busy, auto-select best available GPU.')
    
    return parser.parse_args()

class FeatureExtractor(torch.nn.Module):
    def __init__(self, backbone, layers_to_extract_from, device, input_shape):
        super(FeatureExtractor, self).__init__()
        self.backbone = backbone.to(device)
        self.layers_to_extract_from = layers_to_extract_from
        self.device = device
        self.input_shape = input_shape
        self.patch_maker = PatchMaker(3, stride=1)
        self.forward_modules = torch.nn.ModuleDict({})

        feature_aggregator = NetworkFeatureAggregator(
            self.backbone, self.layers_to_extract_from, self.device
        )
        feature_dimensions = feature_aggregator.feature_dimensions(input_shape)
        self.forward_modules["feature_aggregator"] = feature_aggregator

        preprocessing = Preprocessing(feature_dimensions, 1024)
        self.forward_modules["preprocessing"] = preprocessing

        preadapt_aggregator = Aggregator(target_dim=OUT_CHANNELS)

        _ = preadapt_aggregator.to(self.device)

        self.forward_modules["preadapt_aggregator"] = preadapt_aggregator

        self.forward_modules.eval()

    @torch.no_grad()
    def embed(self, images):
        """Returns feature embeddings for images."""

        _ = self.forward_modules["feature_aggregator"].eval()
        features = self.forward_modules["feature_aggregator"](images)

        features = [features[layer] for layer in self.layers_to_extract_from]

        features = [
            self.patch_maker.patchify(x, return_spatial_info=True) for x in
            features
        ]
        patch_shapes = [x[1] for x in features]
        features = [x[0] for x in features]
        ref_num_patches = patch_shapes[0]

        for i in range(1, len(features)):
            _features = features[i]
            patch_dims = patch_shapes[i]

            _features = _features.reshape(
                _features.shape[0], patch_dims[0], patch_dims[1],
                *_features.shape[2:]
            )
            _features = _features.permute(0, -3, -2, -1, 1, 2)
            perm_base_shape = _features.shape
            _features = _features.reshape(-1, *_features.shape[-2:])
            _features = F.interpolate(
                _features.unsqueeze(1),
                size=(ref_num_patches[0], ref_num_patches[1]),
                mode="bilinear",
                align_corners=False,
            )
            _features = _features.squeeze(1)
            _features = _features.reshape(
                *perm_base_shape[:-2], ref_num_patches[0], ref_num_patches[1]
            )
            _features = _features.permute(0, -2, -1, 1, 2, 3)
            _features = _features.reshape(len(_features), -1,
                                          *_features.shape[-3:])
            features[i] = _features
        features = [x.reshape(-1, *x.shape[-3:]) for x in features]

        # As different feature backbones & patching provide differently
        # sized features, these are brought into the correct form here.
        features = self.forward_modules["preprocessing"](features)
        features = self.forward_modules["preadapt_aggregator"](features)
        features = torch.reshape(features, (-1, 64, 64, OUT_CHANNELS))
        features = torch.permute(features, (0, 3, 1, 2))

        return features


# Image handling classes.
class PatchMaker:
    def __init__(self, patchsize, stride=None):
        self.patchsize = patchsize
        self.stride = stride

    def patchify(self, features, return_spatial_info=False):
        """Convert a tensor into a tensor of respective patches.
        Args:
            x: [torch.Tensor, bs x c x w x h]
        Returns:
            x: [torch.Tensor, bs * w//stride * h//stride, c, patchsize,
            patchsize]
        """
        padding = int((self.patchsize - 1) / 2)
        unfolder = torch.nn.Unfold(
            kernel_size=self.patchsize, stride=self.stride, padding=padding,
            dilation=1
        )
        unfolded_features = unfolder(features)
        number_of_total_patches = []
        for s in features.shape[-2:]:
            n_patches = (
                                s + 2 * padding - 1 * (self.patchsize - 1) - 1
                        ) / self.stride + 1
            number_of_total_patches.append(int(n_patches))
        unfolded_features = unfolded_features.reshape(
            *features.shape[:2], self.patchsize, self.patchsize, -1
        )
        unfolded_features = unfolded_features.permute(0, 4, 1, 2, 3)

        if return_spatial_info:
            return unfolded_features, number_of_total_patches
        return unfolded_features


class Preprocessing(torch.nn.Module):
    def __init__(self, input_dims, output_dim):
        super(Preprocessing, self).__init__()
        self.input_dims = input_dims
        self.output_dim = output_dim

        self.preprocessing_modules = torch.nn.ModuleList()
        for input_dim in input_dims:
            module = MeanMapper(output_dim)
            self.preprocessing_modules.append(module)

    def forward(self, features):
        _features = []
        for module, feature in zip(self.preprocessing_modules, features):
            _features.append(module(feature))
        return torch.stack(_features, dim=1)


class MeanMapper(torch.nn.Module):
    def __init__(self, preprocessing_dim):
        super(MeanMapper, self).__init__()
        self.preprocessing_dim = preprocessing_dim

    def forward(self, features):
        features = features.reshape(len(features), 1, -1)
        return F.adaptive_avg_pool1d(features,
                                     self.preprocessing_dim).squeeze(1)


class Aggregator(torch.nn.Module):
    def __init__(self, target_dim):
        super(Aggregator, self).__init__()
        self.target_dim = target_dim

    def forward(self, features):
        """Returns reshaped and average pooled features."""
        # batchsize x number_of_layers x input_dim -> batchsize x target_dim
        features = features.reshape(len(features), 1, -1)
        features = F.adaptive_avg_pool1d(features, self.target_dim)
        return features.reshape(len(features), -1)


class NetworkFeatureAggregator(torch.nn.Module):
    """Efficient extraction of network features."""

    def __init__(self, backbone, layers_to_extract_from, device):
        super(NetworkFeatureAggregator, self).__init__()
        """Extraction of network features.

        Runs a network only to the last layer of the list of layers where
        network features should be extracted from.

        Args:
            backbone: torchvision.model
            layers_to_extract_from: [list of str]
        """
        self.layers_to_extract_from = layers_to_extract_from
        self.backbone = backbone
        self.device = device
        if not hasattr(backbone, "hook_handles"):
            self.backbone.hook_handles = []
        for handle in self.backbone.hook_handles:
            handle.remove()
        self.outputs = {}

        for extract_layer in layers_to_extract_from:
            forward_hook = ForwardHook(
                self.outputs, extract_layer, layers_to_extract_from[-1]
            )
            if "." in extract_layer:
                extract_block, extract_idx = extract_layer.split(".")
                network_layer = backbone.__dict__["_modules"][extract_block]
                if extract_idx.isnumeric():
                    extract_idx = int(extract_idx)
                    network_layer = network_layer[extract_idx]
                else:
                    network_layer = network_layer.__dict__["_modules"][
                        extract_idx]
            else:
                network_layer = backbone.__dict__["_modules"][extract_layer]

            if isinstance(network_layer, torch.nn.Sequential):
                self.backbone.hook_handles.append(
                    network_layer[-1].register_forward_hook(forward_hook)
                )
            else:
                self.backbone.hook_handles.append(
                    network_layer.register_forward_hook(forward_hook)
                )
        self.to(self.device)

    def forward(self, images):
        self.outputs.clear()
        with torch.no_grad():
            # The backbone will throw an Exception once it reached the last
            # layer to compute features from. Computation will stop there.
            try:
                _ = self.backbone(images)
            except LastLayerToExtractReachedException:
                pass
        return self.outputs

    def feature_dimensions(self, input_shape):
        """Computes the feature dimensions for all layers given input_shape."""
        _input = torch.ones([1] + list(input_shape)).to(self.device)
        _output = self(_input)
        return [_output[layer].shape[1] for layer in
                self.layers_to_extract_from]


class ForwardHook:
    """
    신경망의 특정 레이어에서 중간 결과를 가로채는 메커니즘
    모델을 수정하지 않고 내부 동작을 관찰/제어할 수 있는 도구
    """
    def __init__(self, hook_dict, layer_name: str, last_layer_to_extract: str):
        self.hook_dict = hook_dict  # 특징을 저장할 딕셔너리
        self.layer_name = layer_name    # 현재 레이어 이름
        self.raise_exception_to_break = copy.deepcopy(layer_name == last_layer_to_extract)  # 마지막 레이어인지 확인

    def __call__(self, module, input, output):
        self.hook_dict[self.layer_name] = output    # 특징 저장
        
        # 마지막 레이어에 도달하면 예외 발생시켜 순전파 중단
        if self.raise_exception_to_break:   
            raise LastLayerToExtractReachedException()
        return None


class LastLayerToExtractReachedException(Exception):
    """
    WideResNet101-2에서 특정 레이어까지만 계산하고 나머지는 건너뛰는 조기 종료 예외
    """
    pass



# 논문 속 Appendix A.2. Distillation 재현
def main():
    # 재현성을 위한 시드 고정
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)

    # argparse 설정
    config = get_argparse()

    os.makedirs(config.output_folder, exist_ok=True)

    # GPU 디바이스 설정
    device, selected_gpu = setup_gpu_device(preferred_gpu=config.gpu, verbose=True)

    # Wide_ResNet101_2 모델을 백본으로 사용
    backbone = torchvision.models.wide_resnet101_2(weights=Wide_ResNet101_2_Weights.IMAGENET1K_V1)
    
    # Wide ResNet101의 layer2, layer3에서 특징 추출
    extractor = FeatureExtractor(backbone=backbone,
                                 layers_to_extract_from=['layer2', 'layer3'],
                                 device=device,
                                 input_shape=(3, 512, 512))

    # PDN 모델 선택
    if config.model_size == 'small':
        pdn = get_pdn_small(out_channels=OUT_CHANNELS, padding=True)
    elif config.model_size == 'small_256':
        pdn = get_pdn_small(out_channels=256, padding=True)
    elif config.model_size == 'medium':
        pdn = get_pdn_medium(out_channels=OUT_CHANNELS, padding=True)
    elif config.model_size == 'conv3x3_rf27_384':
        pdn = get_pdn_full_conv3x3_rf27(out_channels=384)
    elif config.model_size == 'conv3x3_rf27_256':
        pdn = get_pdn_full_conv3x3_rf27(out_channels=256)
    elif config.model_size == 'conv3x3_rf31_384':
        pdn = get_pdn_full_conv3x3_rf31(out_channels=384)
    elif config.model_size == 'conv3x3_rf31_256':
        pdn = get_pdn_full_conv3x3_rf31(out_channels=256)
    elif config.model_size == 'conv3x3_rf35_384':
        pdn = get_pdn_full_conv3x3_rf35(out_channels=384)
    elif config.model_size == 'conv3x3_rf35_256':
        pdn = get_pdn_full_conv3x3_rf35(out_channels=256)
    elif config.model_size == 'conv3x3_rf39_384':
        pdn = get_pdn_full_conv3x3_rf39(out_channels=384)
    elif config.model_size == 'conv3x3_rf39_256':
        pdn = get_pdn_full_conv3x3_rf39(out_channels=256)
    elif config.model_size == 'conv3x3_rf43_384':
        pdn = get_pdn_full_conv3x3_rf43(out_channels=384)
    elif config.model_size == 'conv3x3_rf43_256':
        pdn = get_pdn_full_conv3x3_rf43(out_channels=256)
    elif config.model_size == 'conv3x3_rf43_2_384':
        pdn = get_pdn_full_conv3x3_rf43_2(out_channels=384)
    elif config.model_size == 'conv3x3_rf43_2_256':
        pdn = get_pdn_full_conv3x3_rf43_2(out_channels=256)
    elif config.model_size == 'conv3x3_rf51':
        pdn = get_pdn_full_conv3x3_rf51(out_channels=OUT_CHANNELS)
    elif config.model_size == 'conv3x3_rf59_384':
        pdn = get_pdn_full_conv3x3_rf59(out_channels=384)
    elif config.model_size == 'conv3x3_rf59_256':
        pdn = get_pdn_full_conv3x3_rf59(out_channels=256)
    else:
        raise Exception()

    train_set = ImageFolderWithoutTarget(root=config.imagenet_train_path, transform=get_pretraining_transform)
    train_loader = DataLoader(dataset=train_set, batch_size=config.batch_size, shuffle=True, num_workers=7, pin_memory=True)
    train_loader = InfiniteDataloader(loader=train_loader)

    channel_mean, channel_std = feature_normalization(extractor=extractor, train_loader=train_loader, device=device)

    # PDN 모델 훈련
    pdn.train()
    if is_cuda_device(device):
        pdn = pdn.cuda()
        
    # 옵티마이저 설정 (Adam, 학습률 1e-4, 가중치 감쇠 1e-5)
    optimizer = torch.optim.Adam(pdn.parameters(), lr=1e-4, weight_decay=1e-5)

    tqdm_obj = tqdm(range(config.train_steps), desc='PDN Training')
    for iteration, (image_fe, image_pdn) in zip(tqdm_obj, train_loader):
        if is_cuda_device(device):
            image_fe = image_fe.cuda()
            image_pdn = image_pdn.cuda()
        
        target = extractor.embed(image_fe)
        #  compute normalized features
        target = (target - channel_mean) / channel_std
        #  forward PDN
        prediction = pdn(image_pdn)
        # MSE loss
        loss = torch.mean(input=(target - prediction)**2)

        # 역전파 및 최적화
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        tqdm_obj.set_description(desc=f'{(loss.item())}')

    # 최종 모델 저장
    torch.save(obj=pdn, f=os.path.join(config.output_folder, f'teacher_{config.model_size}_final.pth'))
    torch.save(obj=pdn.state_dict(), f=os.path.join(config.output_folder, f'teacher_{config.model_size}_final_state.pth'))
    # 저장 내용: 모델 구조 + 가중치

if __name__ == '__main__':
    main()
