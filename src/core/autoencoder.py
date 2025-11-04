from torch import nn



def get_autoencoder(out_channels=384, latency_test=False):
    """
    오토인코더 모델 정의
    
    오픈소스 라이브러리에서 제공하는 오토인코더를 사용하지 않고, 직접 구현한 이유:
    - 모델 구조를 논문에 맞게 정확히 구현하기 위해
    - 일반 AE는 ConvTranspose2d로 업샘플링하지만, 논문에서는 bilinear + conv + dropout 조합으로 업샘플링
    """
    latency_critical = 56 if latency_test else 64
    
    model = nn.Sequential(
        # ENCODER
        # EncConv-1
        nn.Conv2d(in_channels=3, out_channels=32, kernel_size=4, stride=2, padding=1),
        nn.ReLU(inplace=True),
        # EncConv-2
        nn.Conv2d(in_channels=32, out_channels=32, kernel_size=4, stride=2, padding=1),
        nn.ReLU(inplace=True),
        # EncConv-3
        nn.Conv2d(in_channels=32, out_channels=64, kernel_size=4, stride=2, padding=1),
        nn.ReLU(inplace=True),
        # EncConv-4
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=4, stride=2, padding=1),
        nn.ReLU(inplace=True),
        # EncConv-5
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=4, stride=2, padding=1),
        nn.ReLU(inplace=True),
        # EncConv-6
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=8),
        
        # DECODER
        # Bilinear-1
        nn.Upsample(size=3, mode='bilinear'),
        # DecConv-1
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=4, stride=1, padding=2),
        nn.ReLU(inplace=True),
        # Dropout-2
        nn.Dropout(0.2),
        # Bilinear-2
        nn.Upsample(size=8, mode='bilinear'),
        # DecConv-2
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=4, stride=1, padding=2),
        nn.ReLU(inplace=True),
        # Dropout-2
        nn.Dropout(0.2),
        # Bilinear-3
        nn.Upsample(size=15, mode='bilinear'),
        # DecConv-3
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=4, stride=1, padding=2),
        nn.ReLU(inplace=True),
        # Dropout-3
        nn.Dropout(0.2),
        # Bilinear-4
        nn.Upsample(size=32, mode='bilinear'),
        # DecConv-4
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=4, stride=1, padding=2),
        nn.ReLU(inplace=True),
        # Dropout-4
        nn.Dropout(0.2),
        # Bilinear-5
        nn.Upsample(size=63, mode='bilinear'),
        # DecConv-5
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=4, stride=1, padding=2),
        nn.ReLU(inplace=True),
        # Dropout-5
        nn.Dropout(0.2),
        # Bilinear-6
        nn.Upsample(size=127, mode='bilinear'),
        # DecConv-6
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=4, stride=1, padding=2),
        nn.ReLU(inplace=True),
        # Dropout-6
        nn.Dropout(0.2),
        # Bilinear-7
        nn.Upsample(size=latency_critical, mode='bilinear'),
        # DecConv-7
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1),
        nn.ReLU(inplace=True),
        # DecConv-8
        nn.Conv2d(in_channels=64, out_channels=out_channels, kernel_size=3, stride=1, padding=1)
    )

    return model


def get_autoencoder_transpose(out_channels=384, latency_test=False):
    """
    오토인코더 모델 (Bilinear Upsample 제거 버전)
    - nn.Upsample → nn.ConvTranspose2d 로 대체
    - 업샘플 해상도는 원래 업샘플 크기와 유사하도록 stride와 kernel로 조절
    """
    latency_critical = 56 if latency_test else 64

    model = nn.Sequential(
        # ENCODER
        nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True),
        nn.Conv2d(32, 32, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True),
        nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True),
        nn.Conv2d(64, 64, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True),
        nn.Conv2d(64, 64, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True),
        nn.Conv2d(64, 64, kernel_size=8),  # bottleneck

        # DECODER with ConvTranspose2d
        nn.ConvTranspose2d(64, 64, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True),
        nn.Dropout(0.2),
        nn.ConvTranspose2d(64, 64, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True),
        nn.Dropout(0.2),
        nn.ConvTranspose2d(64, 64, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True),
        nn.Dropout(0.2),
        nn.ConvTranspose2d(64, 64, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True),
        nn.Dropout(0.2),
        nn.ConvTranspose2d(64, 64, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True),
        nn.Dropout(0.2),
        nn.ConvTranspose2d(64, 64, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True),

        # 마지막 출력 해상도 보정
        nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1), nn.ReLU(inplace=True),
        nn.Conv2d(64, out_channels, kernel_size=3, stride=1, padding=1)
    )

    return model


def get_autoencoder_6upsample(out_channels=384, latency_test=False):
    latency_critical = 56 if latency_test else 64

    model = nn.Sequential(
        # ----- ENCODER -----
        nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1),  # 64 -> 32
        nn.ReLU(inplace=True),
        nn.Conv2d(32, 32, kernel_size=4, stride=2, padding=1), # 32 -> 16
        nn.ReLU(inplace=True),
        nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1), # 16 -> 8
        nn.ReLU(inplace=True),
        nn.Conv2d(64, 64, kernel_size=4, stride=2, padding=1), # 8 -> 4
        nn.ReLU(inplace=True),
        nn.Conv2d(64, 64, kernel_size=4, stride=2, padding=1), # 4 -> 2
        nn.ReLU(inplace=True),
        nn.Conv2d(64, 64, kernel_size=2),                      # 2 -> 1

        # ----- DECODER (2x 업샘플 반복, 총 6단계) -----
        nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),  # 1 -> 2
        nn.Conv2d(64, 64, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),

        nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),  # 2 -> 4
        nn.Conv2d(64, 64, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),

        nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),  # 4 -> 8
        nn.Conv2d(64, 64, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),

        nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),  # 8 -> 16
        nn.Conv2d(64, 64, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),

        nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),  # 16 -> 32
        nn.Conv2d(64, 64, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),

        nn.Upsample(size=latency_critical, mode='bilinear', align_corners=False),  # 32 -> 64
        nn.Conv2d(64, 64, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),

        nn.Conv2d(64, out_channels, kernel_size=3, padding=1)  # Final output
    )

    return model

def depthwise_separable_conv(in_channels, out_channels, kernel_size, stride=1, padding=0):
    """
    Depthwise Separable Convolution: Depthwise + Pointwise
    """
    return nn.Sequential(
        nn.Conv2d(in_channels, in_channels, kernel_size, stride, padding, groups=in_channels),  # Depthwise
        nn.Conv2d(in_channels, out_channels, kernel_size=1)  # Pointwise
    )

def get_autoencoder_depthwise(out_channels=384, latency_test=False):
    """
    Depthwise Separable Conv 적용된 오토인코더
    """
    latency_critical = 56 if latency_test else 64

    model = nn.Sequential(
        # ENCODER
        depthwise_separable_conv(3, 32, kernel_size=4, stride=2, padding=1),
        nn.ReLU(inplace=True),
        depthwise_separable_conv(32, 32, kernel_size=4, stride=2, padding=1),
        nn.ReLU(inplace=True),
        depthwise_separable_conv(32, 64, kernel_size=4, stride=2, padding=1),
        nn.ReLU(inplace=True),
        depthwise_separable_conv(64, 64, kernel_size=4, stride=2, padding=1),
        nn.ReLU(inplace=True),
        depthwise_separable_conv(64, 64, kernel_size=4, stride=2, padding=1),
        nn.ReLU(inplace=True),
        depthwise_separable_conv(64, 64, kernel_size=8),

        # DECODER
        nn.Upsample(size=3, mode='bilinear'),
        depthwise_separable_conv(64, 64, kernel_size=4, padding=2),
        nn.ReLU(inplace=True),
        nn.Dropout(0.2),

        nn.Upsample(size=8, mode='bilinear'),
        depthwise_separable_conv(64, 64, kernel_size=4, padding=2),
        nn.ReLU(inplace=True),
        nn.Dropout(0.2),

        nn.Upsample(size=15, mode='bilinear'),
        depthwise_separable_conv(64, 64, kernel_size=4, padding=2),
        nn.ReLU(inplace=True),
        nn.Dropout(0.2),

        nn.Upsample(size=32, mode='bilinear'),
        depthwise_separable_conv(64, 64, kernel_size=4, padding=2),
        nn.ReLU(inplace=True),
        nn.Dropout(0.2),

        nn.Upsample(size=63, mode='bilinear'),
        depthwise_separable_conv(64, 64, kernel_size=4, padding=2),
        nn.ReLU(inplace=True),
        nn.Dropout(0.2),

        nn.Upsample(size=127, mode='bilinear'),
        depthwise_separable_conv(64, 64, kernel_size=4, padding=2),
        nn.ReLU(inplace=True),
        nn.Dropout(0.2),

        nn.Upsample(size=latency_critical, mode='bilinear'),
        depthwise_separable_conv(64, 64, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),
        depthwise_separable_conv(64, out_channels, kernel_size=3, padding=1)
    )

    return model
