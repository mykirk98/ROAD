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
        nn.Conv2d(in_channels=3, out_channels=32, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True),
        nn.Conv2d(in_channels=32, out_channels=32, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True),
        nn.Conv2d(in_channels=32, out_channels=64, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True),
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True),
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True),
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=8),
        
        # DECODER
        nn.Upsample(size=3, mode='bilinear'),
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=4, stride=1, padding=2), nn.ReLU(inplace=True),
        nn.Dropout(0.2),

        nn.Upsample(size=8, mode='bilinear'),
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=4, stride=1, padding=2), nn.ReLU(inplace=True),
        nn.Dropout(0.2),
        
        nn.Upsample(size=15, mode='bilinear'),
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=4, stride=1, padding=2), nn.ReLU(inplace=True),
        nn.Dropout(0.2),

        nn.Upsample(size=32, mode='bilinear'),
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=4, stride=1, padding=2), nn.ReLU(inplace=True),
        nn.Dropout(0.2),
        
        nn.Upsample(size=63, mode='bilinear'),
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=4, stride=1, padding=2), nn.ReLU(inplace=True),
        nn.Dropout(0.2),
        
        nn.Upsample(size=127, mode='bilinear'),
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=4, stride=1, padding=2), nn.ReLU(inplace=True),
        nn.Dropout(0.2),
        
        nn.Upsample(size=latency_critical, mode='bilinear'),
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1), nn.ReLU(inplace=True),
        
        nn.Conv2d(in_channels=64, out_channels=out_channels, kernel_size=3, stride=1, padding=1)
    )

    return model


def get_autoencoder_6down6up(out_channels=384, latency_test=False):   # 6downsample + 6upsample
    latency_critical = 56 if latency_test else 64       #FIXME: BEST modle
    #TODO: 업샘플링은 7단계 넘어가면 성능 악화
    #TODO: 다운샘플링 6단계 넘어가면 성능과 무관하게 추론시간 증가
    #TODO: 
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


def get_autoencoder_7down7up(out_channels=384, latency_test=False):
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
        nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True), # 256->128
        # EncConv-2
        nn.Conv2d(32, 32, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True), #128->64
        # EncConv-3
        nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True), #64->32
        # EncConv-4
        nn.Conv2d(64, 64, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True), #32->16
        # EncConv-5
        nn.Conv2d(64, 64, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True), #16->8
        # EncConv-6
        nn.Conv2d(64, 64, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True), #8->4
        # EncConv-7
        nn.Conv2d(64, 64, kernel_size=4), #4->1
        # DECODER
        nn.Upsample(size=3, mode='bilinear'),   # 1 -> 3
        nn.Conv2d(64, 64, kernel_size=4, stride=1, padding=2), nn.ReLU(inplace=True), #3->4
        nn.Dropout(0.2),
        
        nn.Upsample(size=8, mode='bilinear'),   # 4 -> 8
        nn.Conv2d(64, 64, kernel_size=4, stride=1, padding=2), nn.ReLU(inplace=True), #8->9
        nn.Dropout(0.2),

        nn.Upsample(size=15, mode='bilinear'),  # 9 -> 15
        nn.Conv2d(64, 64, kernel_size=4, stride=1, padding=2), nn.ReLU(inplace=True), #15->16
        nn.Dropout(0.2),

        nn.Upsample(size=32, mode='bilinear'),  # 16 -> 32
        nn.Conv2d(64, 64, kernel_size=4, stride=1, padding=2), nn.ReLU(inplace=True), #32->33
        nn.Dropout(0.2),
        
        nn.Upsample(size=63, mode='bilinear'),  # 33 -> 63
        nn.Conv2d(64, 64, kernel_size=4, stride=1, padding=2), nn.ReLU(inplace=True), #63->64
        nn.Dropout(0.2),
        
        nn.Upsample(size=127, mode='bilinear'), # 64 -> 127
        nn.Conv2d(64, 64, kernel_size=4, stride=1, padding=2), nn.ReLU(inplace=True), #127->128
        nn.Dropout(0.2),
        
        nn.Upsample(size=latency_critical, mode='bilinear'), # 128 -> 64
        nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1), nn.ReLU(inplace=True), #64->64
        
        nn.Conv2d(64, out_channels, kernel_size=3, stride=1, padding=1) # Final output
    )

    return model