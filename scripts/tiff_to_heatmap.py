#!/usr/bin/env python3
"""
Convert all TIFF files under a directory to PNG anomaly heatmaps.

Usage:
    python scripts/tiff_to_heatmap.py /path/to/dir [--cmap viridis] [--clip 1,99] [--overwrite]

The script searches recursively for .tif/.tiff files and writes a PNG with the
same basename next to each TIFF (e.g. image.tiff -> image.png).

Notes:
- Uses nearest-neighbor percentile clipping to normalize and preserve binary
  or discrete GT masks when present.
- Requires: tifffile, matplotlib, pillow (PIL). These are already used in the
  project; if missing, install with `pip install tifffile matplotlib pillow`.
"""

from __future__ import annotations
import os
import argparse
from typing import Tuple

import numpy as np
import tifffile
from matplotlib import cm
from PIL import Image


def to_heatmap(arr: np.ndarray,
               clip_percentiles: Tuple[float, float] = (1.0, 99.0),
               cmap_name: str = "viridis",
               size: int | None = None) -> np.ndarray:
    """Convert a 2D (or multi-channel) array to an RGB heatmap (uint8).

    Args:
        arr: input array (H, W) or (H, W, C). If multi-channel, channels are
             averaged to produce a single-channel score map.
        clip_percentiles: tuple (low, high) percentiles used to clip values
                          before normalization. Set both equal to disable.
        cmap_name: matplotlib colormap name.
        size: if provided, resize output image to (size, size).

    Returns:
        rgb uint8 image of shape (H, W, 3).
    """
    if arr is None:
        raise ValueError("Input array is None")

    # If multi-channel, reduce to a single channel by mean
    if arr.ndim > 2:
        arr = np.mean(arr, axis=-1)

    arr = np.asarray(arr, dtype=np.float32)

    p_low, p_high = clip_percentiles
    if p_low is None or p_high is None:
        p_low, p_high = np.min(arr), np.max(arr)
    else:
        # Compute percentiles robustly; if array is constant, percentiles equal
        p_low, p_high = np.percentile(arr, [p_low, p_high])

    if p_high <= p_low:
        # Fallback: normalize by min/max
        amin = np.min(arr)
        amax = np.max(arr)
        if amax == amin:
            norm = np.zeros_like(arr, dtype=np.float32)
        else:
            norm = (arr - amin) / (amax - amin)
    else:
        arr_clipped = np.clip(arr, p_low, p_high)
        norm = (arr_clipped - p_low) / (p_high - p_low)

    norm = np.clip(norm, 0.0, 1.0)

    cmap = cm.get_cmap(cmap_name)
    rgba = cmap(norm)  # returns H x W x 4, floats in [0,1]
    rgb = (rgba[..., :3] * 255).astype(np.uint8)

    # Resize if size is specified
    if size is not None:
        img = Image.fromarray(rgb)
        img = img.resize((size, size), Image.BILINEAR)
        rgb = np.array(img)

    return rgb


def process_file(path: str,
                 out_path: str | None = None,
                 overwrite: bool = False,
                 clip: Tuple[float, float] = (1.0, 99.0),
                 cmap: str = "viridis",
                 size: int | None = None) -> Tuple[str, bool]:
    """Read a TIFF file and save a PNG heatmap.

    If out_path is None, the PNG will be written next to the input TIFF with
    the same basename. If out_path is provided, it will be used as the full
    destination path (directory must exist or be created by caller).

    Returns (out_path, written_bool).
    """
    if out_path is None:
        out_path = os.path.splitext(path)[0] + ".png"

    if os.path.exists(out_path) and not overwrite:
        return out_path, False

    try:
        arr = tifffile.imread(path)
    except Exception as e:
        print(f"[ERROR] Failed to read '{path}': {e}")
        return "", False

    img = to_heatmap(arr, clip_percentiles=clip, cmap_name=cmap, size=size)

    try:
        Image.fromarray(img).save(out_path)
    except Exception as e:
        print(f"[ERROR] Failed to save '{out_path}': {e}")
        return out_path, False

    return out_path, True


def find_tiff_files(root: str):
    for dirpath, dirnames, filenames in os.walk(root):
        for f in filenames:
            if f.lower().endswith(".tif") or f.lower().endswith(".tiff"):
                yield os.path.join(dirpath, f)


def parse_clip(s: str) -> Tuple[float, float]:
    try:
        parts = [float(x) for x in s.split(",")]
        if len(parts) == 1:
            return (parts[0], parts[0])
        if len(parts) >= 2:
            return (parts[0], parts[1])
    except Exception:
        pass
    raise argparse.ArgumentTypeError("clip must be 'low,high' as floats, e.g. '1,99'")


def main():
    p = argparse.ArgumentParser(description="Convert TIFF files to PNG heatmaps (recursive)")
    p.add_argument("--input_dir", default="experiments/small/AE-original/MVTEC_LOCO_AD", help="Root directory to search for TIFF files")
    p.add_argument("--output_dir", default="heatmaps/small/AE-original/MVTEC_LOCO_AD",
                   help="Optional root directory to write converted PNGs. If set, the directory structure under input_dir will be preserved under output_dir.")
    p.add_argument("--cmap", default="jet", help="viridis, plasma, inferno, magma, cividis, ")
    p.add_argument("--clip", default="1,99", type=parse_clip,
                   help="Percentile clipping as 'low,high' (default: 1,99). Use '0,100' to disable clipping.")
    p.add_argument("--size", type=int, choices=[256, None], default=None,
                   help="Output image size. Use 256 for fixed 256x256 output, or omit for original size (default: original)")
    p.add_argument("--overwrite", action="store_true", help="Overwrite existing PNGs")
    p.add_argument("--dry-run", action="store_true", help="List files that would be converted without writing")
    args = p.parse_args()

    input_dir = args.input_dir
    output_dir = args.output_dir

    if not os.path.isdir(input_dir):
        print(f"[ERROR] Input directory not found: {input_dir}")
        raise SystemExit(2)

    found = list(find_tiff_files(input_dir))
    if not found:
        print("No TIFF files found.")
        return

    print(f"Found {len(found)} TIFF files under {input_dir}")

    converted = 0
    skipped = 0
    failed = 0

    for path in found:
        # Determine output path. If an output_dir is provided, preserve the
        # directory structure relative to input_dir under output_dir.
        rel_dir = os.path.relpath(os.path.dirname(path), input_dir)
        if rel_dir == ".":
            rel_dir = ""

        if output_dir:
            target_dir = os.path.join(output_dir, rel_dir) if rel_dir else output_dir
            os.makedirs(target_dir, exist_ok=True)
            out_path = os.path.join(target_dir, os.path.splitext(os.path.basename(path))[0] + ".png")
        else:
            out_path = os.path.splitext(path)[0] + ".png"

        if not args.overwrite and os.path.exists(out_path):
            skipped += 1
            print(f"Skip (exists): {out_path}")
            continue

        print(f"Processing: {path} -> {out_path}")
        if args.dry_run:
            continue

        out, ok = process_file(path, out_path=out_path, overwrite=args.overwrite, clip=args.clip, cmap=args.cmap, size=args.size)
        if ok:
            converted += 1
            # Print saved path and input/output sizes for debugging
            try:
                in_arr = tifffile.imread(path)
                in_h, in_w = in_arr.shape[0], in_arr.shape[1]
            except Exception:
                in_h = in_w = None
            try:
                with Image.open(out) as fo:
                    out_w, out_h = fo.size
            except Exception:
                out_h = out_w = None

            if in_h is not None and out_h is not None:
                print(f"Saved: {out} (in={in_w}x{in_h}, out={out_w}x{out_h})")
            else:
                print(f"Saved: {out}")
        else:
            failed += 1

    print(f"Done. converted={converted}, skipped={skipped}, failed={failed}")


if __name__ == "__main__":
    main()
