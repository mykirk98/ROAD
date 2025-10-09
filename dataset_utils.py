import os



def get_dataset_path(dataset, subdataset):
    """
    데이터셋 경로가 존재하는지 검증하고 유효한 경로를 반환
    
    Args:
        dataset (str): 데이터셋 루트 경로
        subdataset (str): 서브셋 이름 (예: "bottle", "cable" 등)
    
    Returns:
        str: 유효한 데이터셋 경로
    
    Raises:
        Exception: 경로가 존재하지 않을 때
    """
    if os.path.exists(os.path.join(dataset, subdataset)):
        return str(os.path.join(dataset, subdataset))
    else:
        raise Exception(f"데이터셋 경로 오류: {dataset}/{subdataset} 폴더가 존재하지 않습니다.")


def make_output_dir(config, isTrain):
    """
    실험 결과를 저장할 디렉토리 생성 및 경로 반환
    
    Args:
        config: 설정 객체 (dataset, subdataset, exp_id 포함)
        isTrain (bool): True면 훈련용, False면 테스트용 디렉토리 생성
    
    Returns:
        str: 생성된 디렉토리 경로
    """
    tail = "train" if isTrain else "test"
    shorty = "AD" if config.dataset == "MVTEC_AD" else "LOCO"
    
    output_dir = os.path.join("experiments", f"{config.exp_id}_{shorty}_{config.subdataset}", tail)
    os.makedirs(output_dir)
    
    return output_dir


if __name__ == "__main__":
    # 테스트 코드
    try:
        path = get_dataset_path("some_dataset")
        print(f"데이터셋 경로가 유효합니다: {path}")
    except Exception as e:
        print(e)