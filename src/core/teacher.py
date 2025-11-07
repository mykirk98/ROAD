from torch import nn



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

#TODO: pdn_small에서 kernel_size=3으로 변경하고, padding도 변경하여 새로운 모델 생성. 단, 입력, 출력 크기는 동일하게 유지 필요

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

class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, padding=0, stride=1):
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size=kernel_size,
                                   stride=stride, padding=padding, groups=in_channels, bias=False)
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        return self.relu(x)

def get_pdn_small_depthwise(out_channels=384, padding=False):
    if padding:
        pad_mult = 1
    else:
        pad_mult = 0

    model = nn.Sequential(
        # Conv-1
        DepthwiseSeparableConv(in_channels=3, out_channels=128, kernel_size=4, padding=3 * pad_mult),
        # AvgPool-1
        nn.AvgPool2d(kernel_size=2, stride=2, padding=1 * pad_mult),

        # Conv-2
        DepthwiseSeparableConv(in_channels=128, out_channels=256, kernel_size=4, padding=3 * pad_mult),
        # AvgPool-2
        nn.AvgPool2d(kernel_size=2, stride=2, padding=1 * pad_mult),

        # Conv-3
        DepthwiseSeparableConv(in_channels=256, out_channels=256, kernel_size=3, padding=1 * pad_mult),

        # Conv-4 (마지막 conv는 pointwise 성격으로 유지해도 무방)
        nn.Conv2d(in_channels=256, out_channels=out_channels, kernel_size=4)
    )

    return model

def get_pdn_medium_depthwise(out_channels=384, padding=False):
    if padding:
        pad_mult = 1
    else:
        pad_mult = 0

    model = nn.Sequential(
        # Conv-1
        DepthwiseSeparableConv(in_channels=3, out_channels=256, kernel_size=4, padding=3 * pad_mult),
        # AvgPool-1
        nn.AvgPool2d(kernel_size=2, stride=2, padding=1 * pad_mult),

        # Conv-2
        DepthwiseSeparableConv(in_channels=256, out_channels=512, kernel_size=4, padding=3 * pad_mult),
        # AvgPool-2
        nn.AvgPool2d(kernel_size=2, stride=2, padding=1 * pad_mult),

        # Conv-3
        DepthwiseSeparableConv(in_channels=512, out_channels=512, kernel_size=1),

        # Conv-4
        DepthwiseSeparableConv(in_channels=512, out_channels=512, kernel_size=3, padding=1 * pad_mult),

        # Conv-5
        DepthwiseSeparableConv(in_channels=512, out_channels=out_channels, kernel_size=4),

        # Conv-6
        nn.Conv2d(in_channels=out_channels, out_channels=out_channels, kernel_size=1)
    )

    return model

def get_pdn_small_3x3(out_channels=384):    # receptive field가 33-> 19로 감소됨, #TODO: receptive field가 33으로 유지되는 모델 고려해보기
    model = nn.Sequential(
        # Input: (3, 256, 256)
        
        # Block 1: 3 → 64, output: (64, 128, 128)
        nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1),  # downsample
        nn.ReLU(inplace=True),
        nn.Conv2d(64, 64, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),
        
        # Block 2: 64 → 128, output: (128, 64, 64)
        nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),  # downsample
        nn.ReLU(inplace=True),
        nn.Conv2d(128, 128, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),

        # Block 3: 128 → 256
        nn.Conv2d(128, 256, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(256, 256, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),

        # Block 4: 256 → 384
        nn.Conv2d(256, out_channels, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
        # No ReLU here (for better matching teacher feature distribution)
    )
    return model

def get_pdn_medium_3x3(out_channels=384):   # receptive field가 33-> 19로 감소됨, #TODO: receptive field가 33으로 유지되는 모델 고려해보기
    model = nn.Sequential(
        # Input: (3, 256, 256)

        # Block 1: 3 → 64, downsample → (64, 128, 128)
        nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(64, 64, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),

        # Block 2: 64 → 128, downsample → (128, 64, 64)
        nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(128, 128, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),

        # Block 3: 128 → 256, (64×64 유지)
        nn.Conv2d(128, 256, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(256, 256, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),

        # Block 4: 256 → 512, (64×64 유지)
        nn.Conv2d(256, 512, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(512, 512, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),

        # Block 5: 512 → out_channels (384)
        nn.Conv2d(512, out_channels, kernel_size=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, kernel_size=1),
        # 마지막 ReLU 생략 (distribution 유지 위해)
    )
    return model

import torch.nn as nn

def get_pdn_medium_3x3_rf33(out_channels=384):
    model = nn.Sequential(
        # Downsample 1 (256 → 128)
        nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1),
        nn.ReLU(inplace=True),

        nn.Conv2d(64, 64, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),

        # Downsample 2 (128 → 64)
        nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
        nn.ReLU(inplace=True),

        nn.Conv2d(128, 128, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),

        # Deep stack to reach RF = 33
        nn.Conv2d(128, 192, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),

        nn.Conv2d(192, 192, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),

        nn.Conv2d(192, 256, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),

        nn.Conv2d(256, 256, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),

        nn.Conv2d(256, 320, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),

        nn.Conv2d(320, 320, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),

        nn.Conv2d(320, out_channels, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),

        nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
        # Output: (out_channels, 64, 64)
    )
    return model

def get_pdn_medium_3x3_stride1(out_channels=384):
    model = nn.Sequential(
        # Input: (3, 256, 256)

        # Block 1: 3 → 64
        nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
        nn.ReLU(inplace=True),
        nn.AvgPool2d(kernel_size=2, stride=2),  # Downsample → (64, 128, 128)

        # Block 2: 64 → 128
        nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1),
        nn.ReLU(inplace=True),
        nn.AvgPool2d(kernel_size=2, stride=2),  # Downsample → (128, 64, 64)

        # Block 3: 128 → 256
        nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
        nn.ReLU(inplace=True),

        # Block 4: 256 → 512
        nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
        nn.ReLU(inplace=True),

        # Block 5: 512 → 384 (out)
        nn.Conv2d(512, out_channels, kernel_size=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, kernel_size=1),
        # No ReLU at the end
    )
    return model
