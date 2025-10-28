from torchvision import transforms



def get_default_transform(image_size=256) -> transforms.Compose:
    """
    기본 이미지 전처리 변환을 반환
    
    Args:
        image_size (int): 이미지 크기 (기본값: 256)
        
    Returns:
        transforms.Compose: 기본 전처리 파이프라인
    """
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # ImageNet normalization
    ])


def get_autoencoder_transform() -> transforms.RandomChoice:
    """
    Autoencoder용 이미지 증강 변환을 반환
    
    Returns:
        transforms.RandomChoice: 랜덤 색상 변화 변환들
    """
    return transforms.RandomChoice([
        transforms.ColorJitter(brightness=0.2),
        transforms.ColorJitter(contrast=0.2),
        transforms.ColorJitter(saturation=0.2)
    ])


def get_penalty_transform(image_size=256) -> transforms.Compose:
    """
    ImageNet penalty용 이미지 변환을 반환
    
    Args:
        image_size (int): 최종 이미지 크기 (기본값: 256)
        
    Returns:
        transforms.Compose: Penalty용 전처리 파이프라인
    """
    return transforms.Compose([
        transforms.Resize((2 * image_size, 2 * image_size)),
        transforms.RandomGrayscale(0.3),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])


def create_train_transform_function(image_size=256) -> callable:
    """
    훈련용 이미지 변환 함수를 생성하여 반환
    
    Args:
        image_size (int): 이미지 크기 (기본값: 256)
        
    Returns:
        function: 훈련용 변환 함수 (student용, autoencoder용 이미지 쌍 반환)
    """
    default_transform = get_default_transform(image_size)
    transform_ae = get_autoencoder_transform()

    def train_transform(image) -> tuple:
        """
        훈련용 이미지 변환 함수
        
        Args:
            image: 입력 이미지
            
        Returns:
            tuple: (student용 이미지, autoencoder용 이미지)
        """
        return default_transform(image), default_transform(transform_ae(image))
    
    return train_transform


# 전역 변수로 사용할 변환 함수들 (하위 호환성)
def get_transforms(image_size=256) -> tuple:
    """
    모든 변환 함수들을 한번에 반환 (하위 호환성용)
    
    Args:
        image_size (int): 이미지 크기 (기본값: 256)
        
    Returns:
        tuple: (default_transform, transform_ae, train_transform)
    """
    default_transform = get_default_transform(image_size)
    transform_ae = get_autoencoder_transform()
    train_transform = create_train_transform_function(image_size)
    
    return default_transform, transform_ae, train_transform

def get_pretraining_transform(image):
    grayscale_transform = transforms.RandomGrayscale(p=0.1)
    
    image = grayscale_transform(image)
    # Wide_ResNet101_2의 입력 크기: 512x512
    extractor_transform = get_default_transform(image_size=512)
    # PDN의 입력 크기: 256x256
    pdn_transform = get_default_transform(image_size=256)
    
    return extractor_transform(image), pdn_transform(image)

#################### 모듈 테스트용 코드 ####################
if __name__ == "__main__":
    print("=== Image Transforms 테스트 ===")
    
    # 기본 변환 테스트
    default_transform = get_default_transform(256)
    print(f"기본 변환: {default_transform}")
    
    # Autoencoder 변환 테스트
    ae_transform = get_autoencoder_transform()
    print(f"Autoencoder 변환: {ae_transform}")
    
    # 훈련용 변환 함수 테스트
    train_transform = create_train_transform_function(256)
    print(f"훈련용 변환 함수 생성 완료: {train_transform}")
    
    # 전체 변환 함수들 가져오기 테스트
    default, ae, train = get_transforms(256)
    print("✅ 모든 변환 함수 생성 완료!")