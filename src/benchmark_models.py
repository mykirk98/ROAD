#!/usr/bin/env python3
"""
Measure and compare inference latency of PDN (teacher) and AutoEncoder.

Outputs per-model: mean, median, std, p99 latency (seconds) and throughput (images/sec).
"""
import argparse
import time
import numpy as np
import torch
from tools.gpu_utils import setup_gpu_device, is_cuda_device
from core.model_utils import set_PDN, set_AutoEncoder


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--model-size', default='small')
    p.add_argument('--ae_type', default='original')
    p.add_argument('--reps', type=int, default=10000)
    p.add_argument('--warmup', type=int, default=1000)
    p.add_argument('--gpu', type=int, default=None, help='Preferred GPU id (optional)')
    return p.parse_args()


def measure_latency(model, device, input_shape, reps=2000, warmup=200, dtype=torch.float32):
    """Measure per-iteration latency (seconds) for forward passes.
    model: a ready-to-run model in eval mode
    device: device string or torch.device
    returns: numpy array of per-iter latencies (seconds)
    """
    model.eval()
    times = []
    B, C, H, W = input_shape
    # allocate a single input and re-use (move to device inside loop if necessary)
    # For GPU, create on GPU to avoid host->device copy time being included if we want pure kernel latency.

    # If model on GPU, allocate tensor on device; else CPU
    input_device = device
    use_cuda = is_cuda_device(device)

    # For stable timing, run warmup then measure
    with torch.no_grad():
        # pre-create tensors to avoid allocation overhead in timing
        if use_cuda:
            # create once on device
            inp = torch.randn(input_shape, device=input_device, dtype=dtype)
            # warmup
            for _ in range(max(0, warmup)):
                _ = model(inp)
            # measurement
            torch.cuda.synchronize()
            for _ in range(reps):
                start = time.perf_counter()
                _ = model(inp)
                torch.cuda.synchronize()
                end = time.perf_counter()
                times.append(end - start)
        else:
            inp = torch.randn(input_shape, dtype=dtype)
            for _ in range(max(0, warmup)):
                _ = model(inp)
            for _ in range(reps):
                start = time.perf_counter()
                _ = model(inp)
                end = time.perf_counter()
                times.append(end - start)

    return np.array(times)


def summarize_times(times):
    mean = float(np.mean(times))
    throughput = 1 / mean if mean > 0 else float('inf')
    return {
        'mean_s': mean,
        'throughput_imgs_per_s': throughput
    }


def main():
    args = parse_args()

    device, _ = setup_gpu_device(preferred_gpu=args.gpu, verbose=False)
    use_cuda = is_cuda_device(device)

    # choose dtype
    dtype = torch.float16 if use_cuda else torch.float32

    print(f"Device: {device} | use_cuda={use_cuda} | dtype={dtype}")

    # Initialize models
    print('Initializing models...')
    teacher, student, _ = set_PDN(model_size=args.model_size, latency_test=True)
    autoencoder = set_AutoEncoder(ae_type=args.ae_type, latency_test=True)

    # Set eval and move to device
    teacher.eval(); autoencoder.eval(); student.eval()

    if use_cuda:
        # convert to half when fp16 requested
        if dtype == torch.float16:
            teacher.half().cuda()
            autoencoder.half().cuda()
            student.half().cuda()
        else:
            teacher.cuda(); autoencoder.cuda(); student.cuda()

    # Input shape
    input_shape = (1, 3, 256, 256)

    print('Warming up and measuring...')

    # # Measure teacher (PDN)
    # t_times = measure_latency(teacher, device, input_shape, reps=args.reps, warmup=args.warmup, dtype=dtype)
    # print('Teacher (PDN) timing summary:')
    # t_stats = summarize_times(t_times)
    # for k, v in t_stats.items():
    #     print(f'  {k}: {v}')

    # Measure autoencoder
    ae_times = measure_latency(autoencoder, device, input_shape, reps=args.reps, warmup=args.warmup, dtype=dtype)
    print('AutoEncoder timing summary:')
    ae_stats = summarize_times(ae_times)
    for k, v in ae_stats.items():
        print(f'  {k}: {v}')

    # # Optional: compare student too
    # s_times = measure_latency(student, device, input_shape, reps=args.reps, warmup=args.warmup, dtype=dtype)
    # print('Student timing summary:')
    # s_stats = summarize_times(s_times)
    # for k, v in s_stats.items():
    #     print(f'  {k}: {v}')

    # # Simple winner print
    # models_mean = {'teacher': t_stats['mean_s'], 'autoencoder': ae_stats['mean_s'], 'student': s_stats['mean_s']}
    # winner = min(models_mean, key=models_mean.get)
    # print('\nFastest (lowest mean latency):', winner, f"({models_mean[winner]:.6f}s)")


if __name__ == '__main__':
    main()
