from time import time
import numpy as np
import torch.cuda
from core.model_utils import set_PDN, set_AutoEncoder
from tools.gpu_utils import setup_gpu_device, is_cuda_device
from tools.constants import OUT_CHANNELS


# GPU 사용 가능 여부 확인
gpu, _ = setup_gpu_device(preferred_gpu=4, verbose=False)

strPDN = 'conv3x3_rf27'   # small, medium, small_depthwise, medium_depthwise, small_3x3, medium_3x3, medium_3x3_rf33
strAE = 'original'     # original, 6upsample, transpose, depthwise
# strAE = '6down6up'     # original, 6upsample, transpose, depthwise

# 모델 초기화 (EfficientAD의 3가지 핵심 네트워크)
teacher, student, _ = set_PDN(model_size=strPDN, latency_test=False)
autoencoder = set_AutoEncoder(ae_type=strAE, latency_test=False)
print(f"Model Size: {strPDN}\t\t| AutoEncoder Type: {strAE}")

# 추론 모드로 설정 (배치 정규화, 드롭아웃 비활성화)
autoencoder = autoencoder.eval()  # 추론 모드: Dropout, BatchNorm 고정
teacher = teacher.eval()          # 추론 모드: 평가용 상태로 설정
student = student.eval()          # 추론 모드: 학습하지 않고 추론만

# if gpu:
if is_cuda_device(gpu):
    autoencoder.half().cuda()
    teacher.half().cuda()
    student.half().cuda()

quant_mult = torch.e
quant_add = torch.pi
with torch.no_grad():
    times = []
    for rep in range(2000):
        image = torch.randn(1, 3, 256, 256, dtype=torch.float16 if gpu else torch.float32)
        start = time()
        if is_cuda_device(gpu):
            image = image.cuda()

        t = teacher(image)
        s = student(image)

        st_map = torch.mean((t - s[:, :OUT_CHANNELS]) ** 2, dim=1)
        ae = autoencoder(image)
        ae_map = torch.mean((ae - s[:, OUT_CHANNELS:]) ** 2, dim=1)
        st_map = st_map * quant_mult + quant_add
        ae_map = ae_map * quant_mult + quant_add
        result_map = st_map + ae_map
        result_on_cpu = result_map.cpu().numpy()
        timed = time() - start
        times.append(timed)
print(np.mean(times[-1000:]) * 1000)    # ms 단위 출력