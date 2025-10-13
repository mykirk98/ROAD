"""
이상치 지도와 해당 이미지의 정답(classification label)을 이용해 
ROC 곡선 및 AUROC를 계산하는 유틸리티 함수
"""

import numpy as np
from sklearn.metrics import roc_curve, auc


def compute_classification_roc(anomaly_maps, scoring_function, ground_truth_labels):
    """
    이미지 수준의 이상 탐지를 위한 ROC 곡선을 계산합니다.

    Args:
        anomaly_maps (list of np.ndarray): 각 이미지에 대한 이상 맵 (2D 배열).
        scoring_function (function): 이상 맵을 1개의 점수로 요약하는 함수 (예: np.max).
        ground_truth_labels (list of int): 각 이미지에 대한 레이블 (0: 정상, 1: 이상).

    Returns:
        fprs (list of float): false positive rate 리스트
        tprs (list of float): true positive rate 리스트
    """

    assert len(anomaly_maps) == len(ground_truth_labels)

    # 2D 이상 맵을 anomaly score로 요약
    anomaly_scores = list(map(scoring_function, anomaly_maps))
    num_samples = len(anomaly_scores)

    # anomaly score 기준으로 정렬 (낮은 점수부터)
    sorted_samples = sorted(zip(anomaly_scores, ground_truth_labels), key=lambda x: x[0])

    # 정답 레이블에서 정상/이상 샘플 개수 계산
    labels_np = np.array(ground_truth_labels)
    num_ok = np.sum(labels_np == 0)   # 정상
    num_nok = np.sum(labels_np != 0)  # 이상

    # 초기값 설정: 임계값 가장 낮을 때 (모든 이미지를 이상으로 예측)
    fprs = [1.0]  # false positive rate
    tprs = [1.0]  # true positive rate

    # TP / FP 개수 초기화
    num_fp = num_ok
    num_tp = num_nok

    for i, (score, label) in enumerate(sorted_samples):

        # 임계값 초과로 간주되는 샘플 수 감소
        if label == 0:
            num_fp -= 1
        else:
            num_tp -= 1

        # 다음 점수가 현재 점수와 다르거나 마지막이면 현재 point를 추가
        next_score = sorted_samples[i + 1][0] if i < num_samples - 1 else None

        if (next_score != score) or (next_score is None):
            fprs.append(num_fp / num_ok)
            tprs.append(num_tp / num_nok)

    # 결과를 점수가 큰 쪽부터 작은 쪽 순으로 정렬
    return fprs[::-1], tprs[::-1]


def main():
    """
    예시용 메인 함수:
    랜덤 점수를 할당한 toy 데이터셋에서 AUROC 계산
    """

    from generic_util import trapezoid, generate_toy_dataset

    # toy 이미지 데이터 생성
    anomaly_maps, _ = generate_toy_dataset(
        num_images=10000, image_width=30, image_height=30, gt_size=0)

    # 0 또는 1의 랜덤 레이블 부여
    np.random.seed(42)
    labels = np.random.randint(2, size=len(anomaly_maps))

    # ROC 곡선 계산
    fprs, tprs = compute_classification_roc(
        anomaly_maps=anomaly_maps,
        scoring_function=np.max,  # 각 이미지에서 최대값을 이상 점수로 사용
        ground_truth_labels=labels
    )

    # 면적 계산
    au_roc = trapezoid(fprs, tprs)
    print(f"AU-ROC: {au_roc:.4f}")


if __name__ == "__main__":
    main()
