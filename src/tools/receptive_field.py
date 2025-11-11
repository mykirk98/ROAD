"""
Compute receptive field, effective stride and padding for a PDN model built via set_PDN.

Usage:
  python -m src.tools.receptive_field --model_size small --which teacher --latency_test

This script imports `set_PDN` from `core.model_utils`, builds the requested model,
and walks its modules to compute receptive field, stride and padding for a single spatial output unit.

The algorithm is the standard discrete receptive-field propagation:
  rf_new = rf + (k - 1) * jump
  jump_new = jump * stride
  pad_new = pad + padding * jump

Only layers that affect receptive field/stride are considered (Conv2d, AvgPool2d,
MaxPool2d, ConvTranspose2d). Upsample does not increase RF and is skipped.
"""
from __future__ import annotations

import argparse
from typing import Tuple

import torch
import torch.nn as nn

# Make sure project `src` directory is on sys.path so imports like `core.*` work
import os
import sys
this_file = os.path.abspath(__file__)
src_dir = os.path.abspath(os.path.join(os.path.dirname(this_file), '..'))
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from core.model_utils import set_PDN


def _as_int(x):
    # helper to convert kernel/stride/pad to int (handles tuples)
    if isinstance(x, tuple) or isinstance(x, list):
        return int(x[0])
    return int(x)


def analyze_module(module: nn.Module) -> Tuple[int, int, int, list]:
    """
    Analyze receptive field for sequential modules.

    Returns (rf, jump, pad, details)
      - rf: receptive field size (in input pixels)
      - jump: effective stride (distance in input between adjacent output units)
      - pad: effective padding (in input pixels)
      - details: list of per-layer tuples for printing
    """
    rf = 1
    jump = 1
    pad = 0
    details = []

    # flatten traversal for sequential-like modules
    def walk(m: nn.Module):
        # if m has children, traverse them in order; otherwise yield m itself
        children = list(m.children())
        if len(children) == 0:
            yield m
        else:
            for c in children:
                yield from walk(c)

    for layer in walk(module):
        layer_name = layer.__class__.__name__
        if isinstance(layer, (nn.Conv2d,)):
            k = _as_int(layer.kernel_size)
            s = _as_int(layer.stride)
            p = _as_int(layer.padding)
            rf_new = rf + (k - 1) * jump
            jump_new = jump * s
            pad_new = pad + p * jump
            details.append((layer_name, k, s, p, rf, jump, pad, rf_new, jump_new, pad_new))
            rf, jump, pad = rf_new, jump_new, pad_new

        elif isinstance(layer, (nn.AvgPool2d, nn.MaxPool2d)):
            # Pooling changes receptive field similarly to conv
            k = _as_int(layer.kernel_size)
            s = _as_int(layer.stride) if layer.stride is not None else k
            p = _as_int(layer.padding) if hasattr(layer, 'padding') else 0
            rf_new = rf + (k - 1) * jump
            jump_new = jump * s
            pad_new = pad + p * jump
            details.append((layer_name, k, s, p, rf, jump, pad, rf_new, jump_new, pad_new))
            rf, jump, pad = rf_new, jump_new, pad_new

        elif isinstance(layer, (nn.ConvTranspose2d,)):
            # ConvTranspose reduces effective jump (upsampling) — handle conservatively
            # Many implementations invert conv: approximate by reversing formula
            k = _as_int(layer.kernel_size)
            s = _as_int(layer.stride)
            p = _as_int(layer.padding)
            # approximate effect: jump_new = jump / s  (if divisible)
            # We'll note the transpose but won't attempt complex inversion; mark details
            details.append((layer_name, k, s, p, rf, jump, pad, 'transpose', 'transpose', 'transpose'))
            # do not modify rf/jump/pad further in this simple analyzer

        else:
            # other layers (ReLU, BatchNorm, Upsample, Dropout, Sequential wrapper, etc.)
            # do not change receptive field in common conv/pool stacks
            continue

    return rf, jump, pad, details


def pretty_print(details):
    print("Layer analysis (name, k, s, p, rf_before, jump_before, pad_before -> rf_after, jump_after, pad_after):")
    for d in details:
        if d[7] == 'transpose':
            print(f"  {d[0]:20s}  k={d[1]:2} s={d[2]:2} p={d[3]:2}  {d[4]:3d},{d[5]:3d},{d[6]:3d} -> transpose(approx)")
        else:
            print(f"  {d[0]:20s}  k={d[1]:2} s={d[2]:2} p={d[3]:2}  {d[4]:3d},{d[5]:3d},{d[6]:3d} -> {d[7]:3d},{d[8]:3d},{d[9]:3d}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_size', type=str, default='small', help='small|medium|small_depthwise|...')
    parser.add_argument('--which', type=str, choices=['teacher', 'student'], default='teacher')
    args = parser.parse_args()

    teacher, student, _ = set_PDN(args.model_size)
    model = teacher if args.which == 'teacher' else student

    print(f"Model size: {args.model_size}, target: {args.which}")
    print(f"Model class: {model.__class__.__name__}")

    rf, jump, pad, details = analyze_module(model)
    pretty_print(details)
    print('\nFinal receptive field:', rf)
    print('Effective stride (jump):', jump)
    print('Effective padding:', pad)


if __name__ == '__main__':
    main()
