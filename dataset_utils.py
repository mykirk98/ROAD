import os



def validate_dataset_path(dataset_name):
    """
    데이터셋 경로가 존재하는지 검증하고 유효한 경로를 반환
    """
    if os.path.exists(dataset_name):
        return str(dataset_name)
    else:
        raise Exception(f"데이터셋 경로 오류: {dataset_name} 폴더가 존재하지 않습니다.")
    
if __name__ == "__main__":
    # 테스트 코드
    try:
        path = validate_dataset_path("some_dataset")
        print(f"데이터셋 경로가 유효합니다: {path}")
    except Exception as e:
        print(e)