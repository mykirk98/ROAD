from torchvision.datasets import ImageFolder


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
    
    Args:
        loader: PyTorch DataLoader 객체
        
    Yields:
        배치 데이터를 무한히 반복하여 제공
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