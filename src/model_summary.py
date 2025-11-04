#!/usr/bin/env python3
"""
Print detailed model summaries using torchsummary or torchinfo (fallback).

Usage examples:
  python3 src/model_summary.py --model teacher --model-size small --input-size 256 --batch-size 1 --gpu 0
  python3 src/model_summary.py --model autoencoder --ae-type transpose --input-size 256
"""
import argparse
import sys
import torch
from tools.gpu_utils import setup_gpu_device, is_cuda_device
from core.model_utils import set_PDN, set_AutoEncoder


def try_import_summary():
    try:
        from torchsummary import summary as ts_summary
        return 'torchsummary', ts_summary
    except Exception:
        try:
            from torchinfo import summary as ti_summary
            return 'torchinfo', ti_summary
        except Exception:
            return None, None


def count_parameters(model: torch.nn.Module):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--model', choices=['teacher','student','autoencoder','all'], default='teacher')
    p.add_argument('--model-size', default='medium_depthwise')
    p.add_argument('--ae-type', default='original')
    # p.add_argument('--input-size', type=int, default=256)
    p.add_argument('--batch-size', type=int, default=1)
    p.add_argument('--gpu', type=int, default=None)
    p.add_argument('--dtype', choices=['auto','fp16','fp32'], default='fp32')
    return p.parse_args()


def build_models(model_size, ae_type):
    teacher, student, _ = set_PDN(model_size=model_size, latency_test=False)
    autoencoder = set_AutoEncoder(ae_type=ae_type, latency_test=False)
    return teacher, student, autoencoder


def prepare_device(preferred_gpu):
    device, _ = setup_gpu_device(preferred_gpu=preferred_gpu, verbose=False)
    return device


def run_summary(model, input_size, batch_size, device, dtype, summary_impl):
    impl_name, summary_fn = summary_impl
    model.eval()
    # dtype handling
    if dtype == torch.float16 and device is not None and is_cuda_device(device):
        model = model.half()

    if is_cuda_device(device):
        model = model.to(device)

    print(f"\n=== Summary using {impl_name} | device={device} | input_size={input_size} | batch={batch_size} ===")
    # torchsummary expects input_size without batch
    try:
        if impl_name == 'torchsummary':
            # torchsummary takes device string e.g. 'cuda'
            dev_str = 'cuda' if is_cuda_device(device) else 'cpu'
            summary_fn(model, input_size, batch_size=batch_size, device=dev_str)
        else:
            # torchinfo accepts input_size tuple including batch_size when passed via input_data or input_size
            # Use input_size without batch for simplicity
            summary_fn(model, input_size, col_names=["input_size","output_size","num_params","trainable"], verbose=1)
    except Exception as e:
        print('Summary failed:', e)

    total, trainable = count_parameters(model)
    print(f"Total params: {total:,} | Trainable: {trainable:,}")


def main():
    args = parse_args()
    device = prepare_device(args.gpu)

    # decide dtype
    if args.dtype == 'auto':
        dtype = torch.float16 if is_cuda_device(device) else torch.float32
    elif args.dtype == 'fp16':
        dtype = torch.float16
    else:
        dtype = torch.float32

    teacher, student, autoencoder = build_models(args.model_size, args.ae_type)

    summary_impl = try_import_summary()
    if summary_impl[0] is None:
        print('Neither torchsummary nor torchinfo is installed. Install one with pip (recommended: pip install torchinfo).')
        # still print basic param counts
        models = {'teacher': teacher, 'student': student, 'autoencoder': autoencoder}
        for name, m in models.items():
            t, tr = count_parameters(m)
            print(f"{name}: total={t:,}, trainable={tr:,}")
        sys.exit(1)

    # choose which models to print
    input_size = (3, 256, 256)

    to_run = []
    if args.model in ('teacher','all'):
        to_run.append(('teacher', teacher))
    if args.model in ('student','all'):
        to_run.append(('student', student))
    if args.model in ('autoencoder','all'):
        to_run.append(('autoencoder', autoencoder))

    for name, model in to_run:
        print('\n' + '='*60)
        print(f'Model: {name}')
        run_summary(model, input_size, args.batch_size, device, dtype, summary_impl)


if __name__ == '__main__':
    main()
