from torch import nn



def get_autoencoder(out_channels=384, latency_test=False):  # 6 downsample + 7 upsample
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
        nn.Conv2d(in_channels=3, out_channels=32, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True),
        # EncConv-2
        nn.Conv2d(in_channels=32, out_channels=32, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True),
        # EncConv-3
        nn.Conv2d(in_channels=32, out_channels=64, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True),
        # EncConv-4
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True),
        # EncConv-5
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True),
        # EncConv-6
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=8),
        
        # DECODER
        # Bilinear-1
        nn.Upsample(size=3, mode='bilinear'),
        # DecConv-1
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=4, stride=1, padding=2), nn.ReLU(inplace=True),
        # Dropout-2
        nn.Dropout(0.2),
        # Bilinear-2
        nn.Upsample(size=8, mode='bilinear'),
        # DecConv-2
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=4, stride=1, padding=2), nn.ReLU(inplace=True),
        # Dropout-2
        nn.Dropout(0.2),
        # Bilinear-3
        nn.Upsample(size=15, mode='bilinear'),
        # DecConv-3
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=4, stride=1, padding=2), nn.ReLU(inplace=True),
        # Dropout-3
        nn.Dropout(0.2),
        # Bilinear-4
        nn.Upsample(size=32, mode='bilinear'),
        # DecConv-4
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=4, stride=1, padding=2), nn.ReLU(inplace=True),
        # Dropout-4
        nn.Dropout(0.2),
        # Bilinear-5
        nn.Upsample(size=63, mode='bilinear'),
        # DecConv-5
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=4, stride=1, padding=2), nn.ReLU(inplace=True),
        # Dropout-5
        nn.Dropout(0.2),
        # Bilinear-6
        nn.Upsample(size=127, mode='bilinear'),
        # DecConv-6
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=4, stride=1, padding=2), nn.ReLU(inplace=True),
        # Dropout-6
        nn.Dropout(0.2),
        # Bilinear-7
        nn.Upsample(size=latency_critical, mode='bilinear'),
        # DecConv-7
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1), nn.ReLU(inplace=True),
        # DecConv-8
        nn.Conv2d(in_channels=64, out_channels=out_channels, kernel_size=3, stride=1, padding=1)
    )

    return model


def get_autoencoder_transpose(out_channels=384, latency_test=False):    # 6downsample + 6upsample transpose
    """
    오토인코더 모델 (Bilinear Upsample 제거 버전)
    - nn.Upsample → nn.ConvTranspose2d 로 대체
    - 업샘플 해상도는 원래 업샘플 크기와 유사하도록 stride와 kernel로 조절
    """
    latency_critical = 56 if latency_test else 64

    model = nn.Sequential(  #TODO: 다운샘플링 7계층, 업샘플링 7계층짜리 모델 테스트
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


def get_autoencoder_6down6up(out_channels=384, latency_test=False):   # 6downsample + 6upsample
    latency_critical = 56 if latency_test else 64

    model = nn.Sequential(
        # ----- ENCODER -----
        nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True),  # 256 -> 128
        nn.Conv2d(32, 32, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True), # 128 -> 64
        nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True), # 64 -> 32
        nn.Conv2d(64, 64, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True), # 32 -> 16
        nn.Conv2d(64, 64, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True), # 16 -> 8
        nn.Conv2d(64, 64, kernel_size=8), # 8 -> 1

        # ----- DECODER (2x 업샘플 반복, 총 6단계) -----
        nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),  # 1 -> 2
        nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.ReLU(inplace=True),
        nn.Dropout(0.2),

        nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),  # 2 -> 4
        nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.ReLU(inplace=True),
        nn.Dropout(0.2),

        nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),  # 4 -> 8
        nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.ReLU(inplace=True),
        nn.Dropout(0.2),

        nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),  # 8 -> 16
        nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.ReLU(inplace=True),
        nn.Dropout(0.2),

        nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),  # 16 -> 32
        nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.ReLU(inplace=True),
        nn.Dropout(0.2),

        nn.Upsample(size=latency_critical, mode='bilinear', align_corners=False),  # 32 -> 64
        nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.ReLU(inplace=True),
        nn.Dropout(0.2),

        nn.Conv2d(64, out_channels, kernel_size=3, padding=1)  # Final output
    )

    return model

def get_autoencoder_6down6up_nearest(out_channels=384, latency_test=False):   # 6downsample + 6upsample
    latency_critical = 56 if latency_test else 64

    model = nn.Sequential(
        # ----- ENCODER -----
        nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True),  # 256 -> 128
        nn.Conv2d(32, 32, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True), # 128 -> 64
        nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True), # 64 -> 32
        nn.Conv2d(64, 64, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True), # 32 -> 16
        nn.Conv2d(64, 64, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True), # 16 -> 8
        nn.Conv2d(64, 64, kernel_size=8), # 8 -> 1

        # ----- DECODER (2x 업샘플 반복, 총 6단계) -----
        nn.Upsample(scale_factor=2, mode='nearest'),  # 1 -> 2
        nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.ReLU(inplace=True),
        nn.Dropout(0.2),

        nn.Upsample(scale_factor=2, mode='nearest'),  # 2 -> 4
        nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.ReLU(inplace=True),
        nn.Dropout(0.2),

        nn.Upsample(scale_factor=2, mode='nearest'),  # 4 -> 8
        nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.ReLU(inplace=True),
        nn.Dropout(0.2),

        nn.Upsample(scale_factor=2, mode='nearest'),  # 8 -> 16
        nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.ReLU(inplace=True),
        nn.Dropout(0.2),

        nn.Upsample(scale_factor=2, mode='nearest'),  # 16 -> 32
        nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.ReLU(inplace=True),
        nn.Dropout(0.2),

        nn.Upsample(size=latency_critical, mode='nearest'),  # 32 -> 64
        nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.ReLU(inplace=True),
        nn.Dropout(0.2),

        nn.Conv2d(64, out_channels, kernel_size=3, padding=1)  # Final output
    )

    return model

def get_autoencoder_7down6up(out_channels=384, latency_test=False):
    latency_critical = 56 if latency_test else 64

    model = nn.Sequential(
        # ----- ENCODER -----
        nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True),  # 256 -> 128
        nn.Conv2d(32, 32, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True), # 128 -> 64
        nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True), # 64 -> 32
        nn.Conv2d(64, 64, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True), # 32 -> 16
        nn.Conv2d(64, 64, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True), # 16 -> 8
        nn.Conv2d(64, 64, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True), # 8 -> 4
        nn.Conv2d(64, 64, kernel_size=4),                                             # 4 -> 1
        

        # ----- DECODER (2x 업샘플 반복, 총 6단계) -----
        nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),  # 1 -> 2
        nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.ReLU(inplace=True),
        nn.Dropout(0.2),

        nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),  # 2 -> 4
        nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.ReLU(inplace=True),
        nn.Dropout(0.2),

        nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),  # 4 -> 8
        nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.ReLU(inplace=True),
        nn.Dropout(0.2),

        nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),  # 8 -> 16
        nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.ReLU(inplace=True),
        nn.Dropout(0.2),

        nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),  # 16 -> 32
        nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.ReLU(inplace=True),
        nn.Dropout(0.2),

        nn.Upsample(size=latency_critical, mode='bilinear', align_corners=False),  # 32 -> 64
        nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.ReLU(inplace=True),
        nn.Dropout(0.2),

        nn.Conv2d(64, out_channels, kernel_size=3, padding=1)  # Final output
    )

    return model

def get_autoencoder_pro4up(out_channels=384, latency_test=False):
    """
    Progressive 구조를 적용한 오토인코더
    입력: 3 x 256 x 256
    출력: 1 x 384 x 64 x 64
    """
    latency_critical = 56 if latency_test else 64

    model = nn.Sequential(
        # ----------------- ENCODER ----------------- #
        nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True),    # 128x128
        nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True),   # 64x64
        nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True),  # 32x32
        nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True), # 16x16
        nn.Conv2d(256, 512, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True), # 8x8
        nn.Conv2d(512, 512, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True), # 4x4

        # ----------------- DECODER ----------------- #
        nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),  # 8x8
        nn.Conv2d(512, 256, kernel_size=3, stride=1, padding=1), nn.ReLU(inplace=True),
        nn.Dropout(0.2),

        nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),  # 16x16
        nn.Conv2d(256, 128, kernel_size=3, stride=1, padding=1), nn.ReLU(inplace=True),
        nn.Dropout(0.2),

        nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),  # 32x32
        nn.Conv2d(128, 64, kernel_size=3, stride=1, padding=1), nn.ReLU(inplace=True),
        nn.Dropout(0.2),

        nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),  # 64x64
        nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1), nn.ReLU(inplace=True),
        nn.Dropout(0.2),

        nn.Conv2d(64, out_channels, kernel_size=3, stride=1, padding=1),  # 최종 출력: 1 x 384 x 64 x 64
    )

    return model

def get_autoencoder_pro6up(out_channels=384, latency_test=False):
    """
    Progressive 구조의 6계층 디코더 오토인코더
    입력: 3 x 256 x 256
    출력: 1 x 384 x 64 x 64
    """

    latency_critical = 56 if latency_test else 64

    model = nn.Sequential(
        # ----------------- ENCODER ----------------- #
        nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True),    # 128x128
        nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True),   # 64x64
        nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True),  # 32x32
        nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True), # 16x16
        nn.Conv2d(256, 512, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True), # 8x8
        nn.Conv2d(512, 512, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True), # 4x4

        # ----------------- DECODER (6 Upsample Blocks) ----------------- #
        nn.Upsample(scale_factor=1.5, mode='bilinear', align_corners=False),  # 6x6
        nn.Conv2d(512, 512, kernel_size=3, padding=1), nn.ReLU(inplace=True),
        nn.Dropout(0.2),

        nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),  # 12x12
        nn.Conv2d(512, 256, kernel_size=3, padding=1), nn.ReLU(inplace=True),
        nn.Dropout(0.2),

        nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),  # 24x24
        nn.Conv2d(256, 128, kernel_size=3, padding=1), nn.ReLU(inplace=True),
        nn.Dropout(0.2),

        nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),  # 48x48
        nn.Conv2d(128, 64, kernel_size=3, padding=1), nn.ReLU(inplace=True),
        nn.Dropout(0.2),

        nn.Upsample(size=latency_critical, mode='bilinear', align_corners=False),  # 64x64
        nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.ReLU(inplace=True),
        nn.Dropout(0.2),

        nn.Conv2d(64, out_channels, kernel_size=3, stride=1, padding=1),  # 최종 출력: (B, 384, 64, 64)
    )

    return model

def get_autoencoder_6to6(out_channels=384, latency_test=False): 
    """
    인코더는 6계층 유지.
    디코더는 Upsample+Conv 6계층 + Conv1개만 남김.
    출력 크기: 384 x 64 x 64
    """
    latency_critical = 56 if latency_test else 64

    model = nn.Sequential(
        # ----------------- ENCODER (그대로 유지) ----------------- #
        nn.Conv2d(in_channels=3, out_channels=32, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True),
        nn.Conv2d(in_channels=32, out_channels=32, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True),
        nn.Conv2d(in_channels=32, out_channels=64, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True),
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True),
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True),
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=8),  # latent: 1x1

        # ----------------- DECODER (6 Upsample + Conv blocks) ----------------- #
        nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),  # 2x2
        nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.ReLU(inplace=True),
        nn.Dropout(0.2),

        nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),  # 4x4
        nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.ReLU(inplace=True),
        nn.Dropout(0.2),

        nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),  # 8x8
        nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.ReLU(inplace=True),
        nn.Dropout(0.2),

        nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),  # 16x16
        nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.ReLU(inplace=True),
        nn.Dropout(0.2),

        nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),  # 32x32
        nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.ReLU(inplace=True),
        nn.Dropout(0.2),

        nn.Upsample(size=latency_critical, mode='bilinear', align_corners=False),  # 64x64
        nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.ReLU(inplace=True),
        nn.Dropout(0.2),

        # 최종 출력 Conv: 64 → 384
        nn.Conv2d(64, out_channels, kernel_size=3, stride=1, padding=1)
    )

    return model

def get_autoencoder_7to7(out_channels=384, latency_test=False):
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
        nn.Conv2d(in_channels=3, out_channels=32, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True), # 256->128
        # EncConv-2
        nn.Conv2d(in_channels=32, out_channels=32, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True), #128->64
        # EncConv-3
        nn.Conv2d(in_channels=32, out_channels=64, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True), #64->32
        # EncConv-4
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True), #32->16
        # EncConv-5
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True), #16->8
        # EncConv-6
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True), #8->4
        # EncConv-7
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=4), #4->1

        # DECODER
        # Bilinear-1
        nn.Upsample(size=3, mode='bilinear'),
        # DecConv-1
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=4, stride=1, padding=2), nn.ReLU(inplace=True),
        # Dropout-2
        nn.Dropout(0.2),
        # Bilinear-2
        nn.Upsample(size=8, mode='bilinear'),
        # DecConv-2
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=4, stride=1, padding=2), nn.ReLU(inplace=True),
        # Dropout-2
        nn.Dropout(0.2),
        # Bilinear-3
        nn.Upsample(size=15, mode='bilinear'),
        # DecConv-3
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=4, stride=1, padding=2), nn.ReLU(inplace=True),
        # Dropout-3
        nn.Dropout(0.2),
        # Bilinear-4
        nn.Upsample(size=32, mode='bilinear'),
        # DecConv-4
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=4, stride=1, padding=2), nn.ReLU(inplace=True),
        # Dropout-4
        nn.Dropout(0.2),
        # Bilinear-5
        nn.Upsample(size=63, mode='bilinear'),
        # DecConv-5
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=4, stride=1, padding=2), nn.ReLU(inplace=True),
        # Dropout-5
        nn.Dropout(0.2),
        # Bilinear-6
        nn.Upsample(size=127, mode='bilinear'),
        # DecConv-6
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=4, stride=1, padding=2), nn.ReLU(inplace=True),
        # Dropout-6
        nn.Dropout(0.2),
        # Bilinear-7
        nn.Upsample(size=latency_critical, mode='bilinear'),
        # DecConv-7
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1), nn.ReLU(inplace=True),
        # DecConv-8
        nn.Conv2d(in_channels=64, out_channels=out_channels, kernel_size=3, stride=1, padding=1)
    )

    return model

def get_autoencoder_7to8(out_channels=384, latency_test=False):
    """
    인코더는 7계층 유지.
    디코더는 Upsample+Conv 8계층 + Conv1개로 구성.
    출력 크기: (384, 64, 64)
    """
    latency_critical = 56 if latency_test else 64

    model = nn.Sequential(
        # ----------------- ENCODER (7계층 그대로 유지) ----------------- #
        nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True),   # 256→128
        nn.Conv2d(32, 32, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True),  # 128→64
        nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True),  # 64→32
        nn.Conv2d(64, 64, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True),  # 32→16
        nn.Conv2d(64, 64, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True),  # 16→8
        nn.Conv2d(64, 64, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True),  # 8→4
        nn.Conv2d(64, 64, kernel_size=4),                                              # 4→1

        # ----------------- DECODER (8 Upsample+Conv blocks) ----------------- #
        nn.Upsample(size=3, mode='bilinear'),  # 1 → 3
        nn.Conv2d(64, 64, kernel_size=4, stride=1, padding=2), nn.ReLU(inplace=True),
        nn.Dropout(0.2),

        nn.Upsample(size=8, mode='bilinear'),  # 3 → 8
        nn.Conv2d(64, 64, kernel_size=4, stride=1, padding=2), nn.ReLU(inplace=True),
        nn.Dropout(0.2),

        nn.Upsample(size=15, mode='bilinear'),  # 8 → 15
        nn.Conv2d(64, 64, kernel_size=4, stride=1, padding=2), nn.ReLU(inplace=True),
        nn.Dropout(0.2),

        nn.Upsample(size=32, mode='bilinear'),  # 15 → 32
        nn.Conv2d(64, 64, kernel_size=4, stride=1, padding=2), nn.ReLU(inplace=True),
        nn.Dropout(0.2),

        nn.Upsample(size=63, mode='bilinear'),  # 추가 계층: 32 → 63
        nn.Conv2d(64, 64, kernel_size=4, stride=1, padding=2), nn.ReLU(inplace=True),
        nn.Dropout(0.2),

        nn.Upsample(size=95, mode='bilinear'),  # 63 → 95
        nn.Conv2d(64, 64, kernel_size=4, stride=1, padding=2), nn.ReLU(inplace=True),
        nn.Dropout(0.2),

        nn.Upsample(size=127, mode='bilinear'),  # 63 → 127
        nn.Conv2d(64, 64, kernel_size=4, stride=1, padding=2), nn.ReLU(inplace=True),
        nn.Dropout(0.2),

        nn.Upsample(size=latency_critical, mode='bilinear'),  # 127 → 64 (마지막 크기 조정)
        nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1), nn.ReLU(inplace=True),

        # 출력 계층
        nn.Conv2d(64, out_channels, kernel_size=3, stride=1, padding=1)
    )

    return model