#!/usr/bin/env python3
"""
Export original and ground-truth images from MVTEC_LOCO_AD, resized to 1024.

- Reads from dataset root (default: /home/gpuadmin/changseong/dataset/MVTEC_LOCO_AD)
- Exports only anomaly subsets under each class:
  * original: class/test/{logical_anomalies, structural_anomalies}
  * ground_truth: class/ground_truth/{logical_anomalies, structural_anomalies}
- Saves under:
  * heatmaps/original/<class>/<subset>/<filename>.png
  * heatmaps/ground_truth/<class>/<subset>/<filename>.png

Usage:
    python scripts/export_original_and_gt.py \
        --dataset /path/to/MVTEC_LOCO_AD \
        --out-original heatmaps/original \
        --out-gt heatmaps/ground_truth \
        --size 1024
"""

import os
import argparse
from pathlib import Path
from typing import List
from PIL import Image

SUPPORTED_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
ANOMALY_FOLDERS = ["logical_anomalies", "structural_anomalies"]


def collect_images(base: Path) -> List[Path]:
    files: List[Path] = []
    for ext in SUPPORTED_EXTS:
        files.extend(base.rglob(f"*{ext}"))
    return files


def resize_and_save(src: Path, dst: Path, size: int, *, is_mask: bool = False) -> None:
    """Resize an image and save.

    - For original (is_mask=False): convert to RGB and use bilinear.
    - For ground-truth masks (is_mask=True): keep single-channel (L) and use
      nearest-neighbor to preserve discrete values.
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as im:
        if is_mask:
            # Preserve discrete labels by using nearest-neighbor and single-channel
            if im.mode not in ("1", "L"):
                im = im.convert("L")
            im = im.resize((size, size), Image.NEAREST)
        else:
            im = im.convert("RGB")
            im = im.resize((size, size), Image.BILINEAR)
        im.save(dst)


def export_dataset(dataset_root: Path, out_original: Path, out_gt: Path, size: int) -> None:
    classes = [p for p in dataset_root.iterdir() if p.is_dir() and p.name not in {"train", "validation"}]

    for cls in classes:
        # Original images: test anomalies
        test_dir = cls / "test"
        if test_dir.is_dir():
            for subset in ANOMALY_FOLDERS:
                src_dir = test_dir / subset
                if src_dir.is_dir():
                    for img in collect_images(src_dir):
                        # Preserve subfolder structure under the subset (e.g., 000/000.png)
                        rel_path = img.relative_to(src_dir)
                        rel_stem = rel_path.with_suffix("").as_posix()
                        dst = out_original / cls.name / subset / (rel_stem + ".png")
                        try:
                            resize_and_save(img, dst, size, is_mask=False)
                            print(f"[ORIG] {img} -> {dst}")
                        except Exception as e:
                            print(f"[ERROR ORIG] {img}: {e}")

        # Ground-truth masks: ground_truth anomalies
        gt_dir = cls / "ground_truth"
        if gt_dir.is_dir():
            for subset in ANOMALY_FOLDERS:
                src_dir = gt_dir / subset
                if src_dir.is_dir():
                    for img in collect_images(src_dir):
                        # Preserve subfolder structure under the subset (e.g., 000/000.png)
                        rel_path = img.relative_to(src_dir)
                        rel_stem = rel_path.with_suffix("").as_posix()
                        dst = out_gt / cls.name / subset / (rel_stem + ".png")
                        try:
                            resize_and_save(img, dst, size, is_mask=True)
                            print(f"[GT]   {img} -> {dst}")
                        except Exception as e:
                            print(f"[ERROR GT] {img}: {e}")


def main():
    p = argparse.ArgumentParser(description="Export original and GT anomaly images, resized to size")
    p.add_argument("--dataset", default="/home/gpuadmin/changseong/dataset/MVTEC_LOCO_AD", help="Dataset root path")
    p.add_argument("--out-original", default="heatmaps/original", help="Output root for original images")
    p.add_argument("--out-gt", default="heatmaps/ground_truth", help="Output root for ground-truth images")
    p.add_argument("--size", type=int, default=1024, help="Target square size (default: 1024)")
    p.add_argument("--overwrite", action="store_true", help="Overwrite existing files")
    p.add_argument("--limit", type=int, default=None, help="Limit number of images for quick run")
    args = p.parse_args()

    dataset_root = Path(args.dataset)
    out_original = Path(args.out_original)
    out_gt = Path(args.out_gt)

    if not dataset_root.exists():
        print(f"[ERROR] Dataset root not found: {dataset_root}")
        return 2

    # Ensure base output dirs exist
    out_original.mkdir(parents=True, exist_ok=True)
    out_gt.mkdir(parents=True, exist_ok=True)

    # Collect tasks first to support --limit and overwrite logic
    tasks = []
    classes = [p for p in dataset_root.iterdir() if p.is_dir() and p.name not in {"train", "validation"}]
    for cls in classes:
        for parent, root_name in [(cls/"test", "original"), (cls/"ground_truth", "ground_truth")]:
            if not parent.is_dir():
                continue
            for subset in ANOMALY_FOLDERS:
                src_dir = parent / subset
                if not src_dir.is_dir():
                    continue
                for img in collect_images(src_dir):
                    out_root = out_original if root_name == "original" else out_gt
                    # Preserve subfolders relative to subset directory
                    rel_path = img.relative_to(src_dir)
                    rel_stem = rel_path.with_suffix("").as_posix()
                    dst = out_root / cls.name / subset / (rel_stem + ".png")
                    tasks.append((img, dst, root_name))

    if args.limit:
        tasks = tasks[:args.limit]
        print(f"[INFO] Limiting to first {args.limit} images")

    print(f"[INFO] Found {len(tasks)} images to process")

    processed = 0
    skipped = 0
    for img, dst, root_name in tasks:
        if dst.exists() and not args.overwrite:
            skipped += 1
            continue
        try:
            print(f"[{root_name.upper()}] {img} -> {dst}")
            resize_and_save(img, dst, args.size, is_mask=(root_name == "ground_truth"))
            processed += 1
        except Exception as e:
            print(f"[ERROR] {img} -> {dst}: {e}")

    print(f"[DONE] processed={processed}, skipped={skipped}, out_original={out_original}, out_gt={out_gt}")


if __name__ == "__main__":
    main()
