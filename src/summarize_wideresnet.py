#!/usr/bin/env python3
"""
Summarize torchvision.models.wide_resnet101_2 with pretrained weights.

This script attempts to use `torchsummary` (legacy) and falls back to `torchinfo` if not available.
It prints the summary and the total/trainable parameter counts.

Usage:
  python3 src/summarize_wideresnet.py --input-size 512 --batch-size 1 --device cpu
  python3 src/summarize_wideresnet.py --device cuda --batch-size 1

Note: specifying `weights` will download pretrained weights if not present.
"""
import argparse
import torch
import torchvision
from torchvision.models import Wide_ResNet101_2_Weights


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--input-size', type=int, default=512, help='spatial input size H=W (default 512)')
    p.add_argument('--batch-size', type=int, default=1)
    p.add_argument('--device', default=None, help='cpu or cuda (default: auto)')
    p.add_argument('--no-pretrained', action='store_true', help='Do not load pretrained weights')
    return p.parse_args()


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


def print_param_counts(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print('\nParameter counts:')
    print(f'  Total params: {total:,}')
    print(f'  Trainable params: {trainable:,}')


def main():
    args = parse_args()

    # device selection
    if args.device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    print(f'Using device: {device}')

    # load model
    weights = None if args.no_pretrained else Wide_ResNet101_2_Weights.IMAGENET1K_V1
    print('Loading Wide_ResNet101_2', '(pretrained)' if weights is not None else '(random init)')
    model = torchvision.models.wide_resnet101_2(weights=weights)
    model.to(device)

    # prefer eval
    model.eval()

    backend, summary_fn = try_import_summary()
    input_size = (3, args.input_size, args.input_size)

    if backend is None:
        print('Neither torchsummary nor torchinfo is installed. Install one of them (pip install torchsummary or pip install torchinfo)')
        print_param_counts(model)
        return

    print(f'Using summary backend: {backend}')

    try:
        if backend == 'torchsummary':
            # torchsummary signature: summary(model, input_size, batch_size=...)
            summary_fn(model, input_size, batch_size=args.batch_size, device=str(device))
        else:
            # torchinfo summary: summary(model, input_size=(batch, C, H, W), ...)
            summary_fn(model, input_size=(args.batch_size, *input_size), col_names=["input_size", "output_size", "num_params", "kernel_size"], verbose=1)
    except Exception as e:
        print('Summary call failed:', e)

    print_param_counts(model)


if __name__ == '__main__':
    main()
