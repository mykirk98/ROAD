# Receptive field Optimized EfficientAD (PyTorch)

Receptive field Optimized EfficientAD implementation for MVTec AD and MVTec LOCO AD anomaly detection. Training uses the PDN (teacher)–student–autoencoder triad, optional ImageNet penalty, and class-wise normalization for good vs defect samples.

## Highlights
- **Single script for train + inference**: `src/efficientad.py` trains and tests, then prints final image-level AUC.
- **Multiple model sizes**: PDN variants (`small`, `medium`, `3x3rfXX`, `deep7rf33`, `deep8rf33`) and AE types (`original`, `6down6up`, `transpose`).
- **Optional ImageNet penalty**: use external ImageNet train set or disable via `--imagenet_train_path none`.
- **GPU auto-pick or pin**: auto-select a free GPU or fix with `--gpu`.
- **Batch runner**: [scripts/run_exp.sh](scripts/run_exp.sh) schedules class runs across a GPU list.
- **Latency measurement**: [src/benchmark_models.py](src/benchmark_models.py) measures PDN/AE inference latency.

## Requirements
- Python 3.9+
- PyTorch, torchvision, numpy, scikit-learn, tqdm, tifffile
- CUDA-capable environment for acceleration

Example install:
```bash
pip install torch torchvision numpy scikit-learn tqdm tifffile
```

## Dataset Preparation
- MVTec AD: 15 classes (train/good, test/{good, defect}, MVTec layout)
- MVTec LOCO AD: 5 classes (train/good, validation/good, test/{good, defect})

Update dataset roots in [src/tools/constants.py](src/tools/constants.py) (`MVTEC_AD_DIR`, `MVTEC_LOCO_AD_DIR`) to match your environment.

## Quick start (single class)
```bash
python src/efficientad.py \
  --dataset MVTEC_AD \
  --cls bottle \
  --exp_id demo_run \
  --model_size small \
  --ae_type original \
  --imagenet_train_path /path/to/ILSVRC2012_img_train \
  --train_steps 70000 \
  --gpu 0
```
- Set `--imagenet_train_path none` to skip the ImageNet penalty.
- Training and inference run sequentially; final image-level AUC is printed.
- Outputs:
  - Training artifacts: `experiments/<exp_id>/<dataset>/<cls>/train/`
  - Test heatmaps (tiff): `experiments/<exp_id>/<dataset>/<cls>/test/`

## Batch run for multiple classes
Edit and run [scripts/run_exp.sh](scripts/run_exp.sh) to schedule many classes across GPUs.
- `GPUS`: array of GPU IDs
- `MODEL_SIZE`, `AUTOENCODER`, `IMAGENET`, `TRAIN_STEPS`, `EXP_ID`: set as needed
- Set `DRY_RUN=True` to print commands without running

## Latency measurement
```bash
python src/benchmark_models.py --model-size small --ae_type original --reps 1000 --warmup 200 --gpu 0
```
Prints mean inference latency and images/sec.

## Directory overview
- `src/efficientad.py`: main train + inference script
- `src/core/`: PDN/AE definitions, transforms, normalization, map utilities
- `src/tools/`: dataset paths/loaders, GPU utils, constants
- `scripts/`: bulk experiment and evaluation scripts
- `models/`: pretrained teacher weights (examples)
- `results/`: sample JSON outputs
- `visualization/`: heatmap/feature-map visualization scripts

## Tips
- On Windows, provide absolute Windows paths for `--imagenet_train_path` and update dataset roots in constants accordingly.
- For lower GPU memory, choose a smaller `--model_size`; batch size is fixed in code at `BATCH_SIZE=1`.
- Reproducibility: `SEED=42` is applied in code.

## License
See [LICENSE](LICENSE).
