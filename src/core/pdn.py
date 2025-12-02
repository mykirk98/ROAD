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

def get_pdn_3x3rf27(out_channels=384):  # receptive field ≈ 27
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

        # Block 3: 128 → 256, 유지 (64×64)
        nn.Conv2d(128, 256, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(256, 256, kernel_size=1),  # 3x3 하나만 유지
        nn.ReLU(inplace=True),

        # Block 4: 256 → 512, 유지 (64×64)
        nn.Conv2d(256, 512, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),

        # Block 5: 512 → out_channels (384)
        nn.Conv2d(512, out_channels, kernel_size=1),
    )
    return model

def get_pdn_3x3rf31(out_channels=384):   # receptive field : 43
    model = nn.Sequential(
        # Input: (3, 256, 256)

        # Block 1: 3 → 64, downsample → (64, 128, 128)
        nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1),
        nn.ReLU(inplace=True),

        # Block 2: 64 → 128, downsample → (128, 64, 64)
        nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
        nn.ReLU(inplace=True),
        # nn.Conv2d(128, 128, kernel_size=3, padding=1),
        # nn.ReLU(inplace=True),

        # Block 3: 128 → 256, (64×64 유지)
        nn.Conv2d(128, 256, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(256, 256, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),

        # Block 4: 256 → 512, (64×64 유지)
        nn.Conv2d(256, 512, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),

        # Block 5: 512 → out_channels (384)
        nn.Conv2d(512, out_channels, kernel_size=1)
        # 마지막 ReLU 생략 (distribution 유지 위해)
    )
    return model

def get_pdn_3x3rf35(out_channels=384):  # receptive field ≈ 35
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
        nn.Conv2d(128, 128, kernel_size=3, padding=1),  # ← 1x1 → 3x3 변경 (RF 증가)
        nn.ReLU(inplace=True),

        # Block 3: 128 → 256, 유지 (64×64)
        nn.Conv2d(128, 256, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(256, 256, kernel_size=1),  # 3x3 하나만 유지
        nn.ReLU(inplace=True),

        # Block 4: 256 → 512, 유지 (64×64)
        nn.Conv2d(256, 512, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),

        # Block 5: 512 → out_channels (384)
        nn.Conv2d(512, out_channels, kernel_size=1),
    )
    
    return model

def get_pdn_3x3rf39(out_channels=384):   # receptive field : 43
    model = nn.Sequential(
        # Input: (3, 256, 256)

        # Block 1: 3 → 64, downsample → (64, 128, 128)
        nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1),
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

        # Block 5: 512 → out_channels (384)
        nn.Conv2d(512, out_channels, kernel_size=1)
        # 마지막 ReLU 생략 (distribution 유지 위해)
    )
    return model

def get_pdn_3x3rf43(out_channels=384):   # receptive field : 43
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

        # Block 5: 512 → out_channels (384)
        nn.Conv2d(512, out_channels, kernel_size=1),
        # 마지막 ReLU 생략 (distribution 유지 위해)
    )
    return model

def get_pdn_3x3rf51(out_channels=384):   # receptive field : 51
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

def get_pdn_3x3rf59(out_channels=384):   # receptive field : 59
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
        nn.Conv2d(512, 512, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),

        # Block 5: 512 → out_channels (384)
        nn.Conv2d(512, out_channels, kernel_size=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, kernel_size=1),
        # 마지막 ReLU 생략 (distribution 유지 위해)
    )
    return model

def get_pdn_deep7rf33(out_channels=384, padding=True):
    if padding == True:
        pad_mult = 1
    else:
        pad_mult = 0

    model = nn.Sequential(
        # Conv-1
        nn.Conv2d(in_channels=3, out_channels=128, kernel_size=4, padding=3 * pad_mult),
        nn.ReLU(inplace=True),
        # Conv-2
        nn.Conv2d(in_channels=128, out_channels=128, kernel_size=1),
        nn.ReLU(inplace=True),
        # AvgPool-1
        nn.AvgPool2d(kernel_size=2, stride=2, padding=1 * pad_mult),
        # Conv-3
        nn.Conv2d(in_channels=128, out_channels=256, kernel_size=4, padding=3 * pad_mult),
        nn.ReLU(inplace=True),
        # AvgPool-2
        nn.AvgPool2d(kernel_size=2, stride=2, padding=1 * pad_mult),
        # Conv-4
        nn.Conv2d(in_channels=256, out_channels=256, kernel_size=3, padding=1 * pad_mult),
        nn.ReLU(inplace=True),
        # Conv-5
        nn.Conv2d(in_channels=256, out_channels=out_channels, kernel_size=4)
    )
    
    return model

def get_pdn_deep8rf33(out_channels=384, padding=True):
    if padding == True:
        pad_mult = 1
    else:
        pad_mult = 0

    model = nn.Sequential(
        # Conv-1
        nn.Conv2d(in_channels=3, out_channels=128, kernel_size=4, padding=3 * pad_mult),
        nn.ReLU(inplace=True),
        # Conv-2
        nn.Conv2d(in_channels=128, out_channels=128, kernel_size=1),
        nn.ReLU(inplace=True),
        # AvgPool-1
        nn.AvgPool2d(kernel_size=2, stride=2, padding=1 * pad_mult),
        # Conv-3
        nn.Conv2d(in_channels=128, out_channels=256, kernel_size=4, padding=3 * pad_mult),
        nn.ReLU(inplace=True),
        # Conv-4
        nn.Conv2d(in_channels=256, out_channels=256, kernel_size=1),
        nn.ReLU(inplace=True),
        # AvgPool-2
        nn.AvgPool2d(kernel_size=2, stride=2, padding=1 * pad_mult),
        # Conv-5
        nn.Conv2d(in_channels=256, out_channels=256, kernel_size=3, padding=1 * pad_mult),
        nn.ReLU(inplace=True),
        # Conv-6
        nn.Conv2d(in_channels=256, out_channels=out_channels, kernel_size=4)
    )
    return model