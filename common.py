from torch import nn
from torchvision.datasets import ImageFolder





def get_autoencoder(out_channels=384):
    """
    오토인코더 모델 정의
    
    오픈소스 라이브러리에서 제공하는 오토인코더를 사용하지 않고, 직접 구현한 이유:
    - 모델 구조를 논문에 맞게 정확히 구현하기 위해
    - 일반 AE는 ConvTranspose2d로 업샘플링하지만, 논문에서는 bilinear + conv + dropout 조합으로 업샘플링
    """
    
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
        nn.Upsample(size=56, mode='bilinear'),  #FIXME: 논문에서는 64로 되어있음
        # DecConv-7
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1),
        nn.ReLU(inplace=True),
        # DecConv-8
        nn.Conv2d(in_channels=64, out_channels=out_channels, kernel_size=3, stride=1, padding=1)
    )

    return model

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

class ImageFolderWithoutTarget(ImageFolder):
    """
    레이블 없이 이미지만 반환하는 ImageFolder 서브클래스
    PyTorch는 ImageFolder가 (이미지, 레이블) 튜플을 반환하도록 설계되어 있음
    PyTorch는 라벨 없이 불러오는 기능을 따로 제공하지 않음
    """
    def __getitem__(self, index):   # __getitem__ : 인덱스로 접근할 때 호출되는 메서드
        sample, target = super().__getitem__(index)
        # 이미지만 반환
        return sample

class ImageFolderWithPath(ImageFolder):
    """
    레이블과 경로를 모두 반환하는 ImageFolder 서브클래스
    PyTorch는 ImageFolder가 (이미지, 레이블) 튜플을 반환하도록 설계되어 있음
    PyTorch는 경로를 함께 반환하는 기능을 따로 제공하지 않음
    """
    def __getitem__(self, index):
        path, target = self.samples[index]
        sample, target = super().__getitem__(index)
        # 이미지, 타겟, 경로 모두 반환
        return sample, target, path

def InfiniteDataloader(loader):
    """
    무한으로 데이터를 제공하는 제너레이터
    DataLoader는 기본적으로 epoch마다 데이터를 한 번씩만 순회
    무한히 데이터를 제공하려면 epoch가 끝날 때마다 다시 처음부터 시작해야 함
    """
    iterator = iter(loader)
    
    while True:
        try:
            # 다음 배치 반환
            yield next(iterator)
        # 데이터가 끝나면
        except StopIteration:
            # 다시 처음부터 시작
            iterator = iter(loader)