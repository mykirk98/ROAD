#!/usr/bin/env python3
"""
Measure and compare inference latency of PDN (teacher) and AutoEncoder.
Usage examples:
  python3 src/benchmark_models.py --model-size medium --ae_type original --reps 2000 --warmup 200 --batch-size 1 --gpu 0
  python3 src/benchmark_models.py --reps 500 --warmup 50 --batch-size 8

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
    p.add_argument('--model-size', default='medium', choices=['small', 'medium'])
    p.add_argument('--ae_type', default='original')
    p.add_argument('--reps', type=int, default=2000)
    p.add_argument('--warmup', type=int, default=1000)
    p.add_argument('--batch_size', type=int, default=1)
    p.add_argument('--gpu', type=int, default=None, help='Preferred GPU id (optional)')
    p.add_argument('--input_size', type=int, default=256, help='Input image spatial size (default 256)')
    p.add_argument('--dtype', choices=['auto','fp16','fp32'], default='auto', help='Precision to run: auto picks fp16 when GPU available')
    return p.parse_args()


def measure_latency(model, device, input_shape, reps=2000, warmup=200, dtype=torch.float32):
    """Measure per-iteration latency (seconds) for forward passes.
    model: a ready-to-run model in eval mode
    device: device string or torch.device
    input_shape: tuple like (B, C, H, W)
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


def summarize_times(times, batch_size):
    mean = float(np.mean(times))
    median = float(np.median(times))
    std = float(np.std(times))
    p99 = float(np.percentile(times, 99))
    throughput = batch_size / mean if mean > 0 else float('inf')
    return {
        'mean_s': mean,
        'median_s': median,
        'std_s': std,
        'p99_s': p99,
        'throughput_imgs_per_s': throughput
    }


def main():
    args = parse_args()

    device, _ = setup_gpu_device(preferred_gpu=args.gpu, verbose=True)
    use_cuda = is_cuda_device(device)

    # choose dtype
    if args.dtype == 'auto':
        dtype = torch.float16 if use_cuda else torch.float32
    elif args.dtype == 'fp16':
        dtype = torch.float16
    else:
        dtype = torch.float32

    print(f"Device: {device} | use_cuda={use_cuda} | dtype={dtype} | batch_size={args.batch_size}")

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
    input_shape = (args.batch_size, 3, args.input_size, args.input_size)

    print('Warming up and measuring...')

    # Measure teacher (PDN)
    t_times = measure_latency(teacher, device, input_shape, reps=args.reps, warmup=args.warmup, dtype=dtype)
    print('Teacher (PDN) timing summary:')
    t_stats = summarize_times(t_times, args.batch_size)
    for k, v in t_stats.items():
        print(f'  {k}: {v}')

    # Measure autoencoder
    ae_times = measure_latency(autoencoder, device, input_shape, reps=args.reps, warmup=args.warmup, dtype=dtype)
    print('AutoEncoder timing summary:')
    ae_stats = summarize_times(ae_times, args.batch_size)
    for k, v in ae_stats.items():
        print(f'  {k}: {v}')

    # Optional: compare student too
    s_times = measure_latency(student, device, input_shape, reps=args.reps, warmup=args.warmup, dtype=dtype)
    print('Student timing summary:')
    s_stats = summarize_times(s_times, args.batch_size)
    for k, v in s_stats.items():
        print(f'  {k}: {v}')

    # Simple winner print
    models_mean = {'teacher': t_stats['mean_s'], 'autoencoder': ae_stats['mean_s'], 'student': s_stats['mean_s']}
    winner = min(models_mean, key=models_mean.get)
    print('\nFastest (lowest mean latency):', winner, f"({models_mean[winner]:.6f}s)")


if __name__ == '__main__':
    main()
