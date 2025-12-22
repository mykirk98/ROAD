#!/usr/bin/env python3
"""
Create comparison images by aligning four sources in order:
original - ground_truth - 3x3rf39 - small

Assumes the following folder structure under `heatmaps/`:
- original/<class>/<subset>/<id>/<file>.png  (from export script)
- ground_truth/<class>/<subset>/<id>/<file>.png
- 3x3rf39/... mirrors dataset structure (PNG heatmaps)
- small/... mirrors dataset structure (PNG heatmaps)

It matches images by their relative path under class/subset/id/file.
If some source is missing, the sample is skipped (or optionally filled as blank).

Usage:
    python scripts/compare_four_heatmaps.py \
        --root heatmaps \
        --out heatmaps/comparison_four \
        --class splicing_connectors \
        --subset logical_anomalies \
        --limit 100
"""

import os
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from PIL import Image, ImageDraw, ImageFont

ORDER = ["original", "ground_truth", "3x3rf39", "small"]
LABELS_DEFAULT = {
    "original": "Original",
    "ground_truth": "GT",
    "3x3rf39": "3x3rf39",
    "small": "Small",
}

SUPPORTED_EXTS = {".png"}


def load_image(path: Path) -> Optional[Image.Image]:
    try:
        img = Image.open(path).convert("RGB")
        return img
    except Exception:
        return None


def build_comparison(images: List[Tuple[str, Image.Image]], target_height: int = 256, spacing: int = 8,
                     add_labels: bool = True, labels_map: Dict[str, str] = LABELS_DEFAULT) -> Image.Image:
    # Resize all to target height preserving aspect
    resized = []
    for name, img in images:
        w, h = img.size
        if h != target_height:
            new_w = max(1, int(w * (target_height / h)))
            img = img.resize((new_w, target_height), Image.BILINEAR)
        resized.append((name, img))

    label_h = 28 if add_labels else 0
    total_width = sum(img.size[0] for _, img in resized) + spacing * (len(resized) - 1)
    total_height = target_height + label_h
    canvas = Image.new("RGB", (total_width, total_height), (255, 255, 255))

    x = 0
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)
    except Exception:
        font = ImageFont.load_default()

    for name, img in resized:
        if add_labels:
            label = labels_map.get(name, name)
            # Use textbbox if available; fallback to default
            try:
                bbox = draw.textbbox((0, 0), label, font=font)
            except Exception:
                bbox = (0, 0, 0, 0)
            draw.text((x + img.size[0] // 2, 4), label, fill=(0, 0, 0), font=font, anchor="mt")
        canvas.paste(img, (x, label_h))
        x += img.size[0] + spacing

    return canvas


def collect_relative_paths(root: Path, class_name: str, subset: str) -> List[Path]:
    # Gather all relative paths from original; use it as the anchor set
    anchor_root = root / "original" / class_name / subset
    rels: List[Path] = []
    if anchor_root.exists():
        for p in anchor_root.rglob("*.png"):
            rels.append(p.relative_to(anchor_root))
    return rels


def main():
    ap = argparse.ArgumentParser(description="Build four-way comparison images")
    ap.add_argument("--root", default="heatmaps", help="Root folder containing original, ground_truth, 3x3rf39, small")
    ap.add_argument("--out", default="heatmaps/tmpcomparison_four", help="Output folder root")
    ap.add_argument("--class", dest="class_name", default="screw_bag", help="Class folder name")
    ap.add_argument("--subset", default="logical_anomalies", help="Subset folder name (logical_anomalies or structural_anomalies)")
    ap.add_argument("--height", type=int, default=256, help="Target height of each tile (default: 256)")
    ap.add_argument("--limit", type=int, default=None, help="Limit number of comparisons")
    ap.add_argument("--skip-missing", action="store_true", help="Skip if any of the four images is missing (default: True)")
    args = ap.parse_args()

    root = Path(args.root)
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    rels = collect_relative_paths(root, args.class_name, args.subset)
    if args.limit:
        rels = rels[:args.limit]

    print(f"[INFO] Found {len(rels)} anchor images under original/{args.class_name}/{args.subset}")

    processed = 0
    skipped = 0
    for rel in rels:
        # For our exported originals, rel likely is just '<file>.png'
        file_only = rel.name
        id_folder = rel.stem  # e.g., '042' -> ground_truth/<subset>/042/000.png

        sources: List[Tuple[str, Path]] = []
        for name in ORDER:
            if name == "original":
                src = root / name / args.class_name / args.subset / file_only
            elif name == "ground_truth":
                # MVTEC LOCO GT layout: ground_truth/<subset>/<id>/000.png
                src = root / name / args.class_name / args.subset / id_folder / "000.png"
            elif name in ("3x3rf39", "small"):
                # Model heatmaps: <model>/AE-original/MVTEC_LOCO_AD/<class>/test/<subset>/<file>
                src = root / name / "AE-original" / "MVTEC_LOCO_AD" / args.class_name / "test" / args.subset / file_only
            else:
                src = root / name / args.class_name / args.subset / rel
            sources.append((name, src))

        # Load images; handle missing
        imgs: List[Tuple[str, Image.Image]] = []
        missing = False
        for name, src in sources:
            if not src.exists():
                missing = True
                break
            img = load_image(src)
            if img is None:
                missing = True
                break
            imgs.append((name, img))

        if missing and (args.skip_missing or True):
            skipped += 1
            continue

        comp = build_comparison(imgs, target_height=args.height, add_labels=True)

        out_path = out_root / args.class_name / args.subset / rel
        out_path.parent.mkdir(parents=True, exist_ok=True)
        comp.save(out_path)
        processed += 1
        if processed % 50 == 0:
            print(f"[INFO] Processed {processed}")

    print(f"[DONE] processed={processed}, skipped={skipped}, out={out_root}")


if __name__ == "__main__":
    main()
