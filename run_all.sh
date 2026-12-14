#!/usr/bin/env bash
# Reproduce everything from scratch (about 40 min on a 2-core CPU, much faster with a GPU).
set -e
pip install -r requirements.txt
mkdir -p weights && [ -f weights/mobilenetv3_large_100_imagenet.pth ] || curl -L -o weights/mobilenetv3_large_100_imagenet.pth https://github.com/huggingface/pytorch-image-models/releases/download/v0.1-weights/mobilenetv3_large_100_ra-f55367f5.pth   # ImageNet weights
python scripts/get_data.py --out data --per-class 160                       # 1. data
python train.py --data data --epochs 8 --field-p 0.6 --out weights/fasalrakshak.pt          # 2. main model
python train.py --data data --epochs 8 --field-p 0.0 --out weights/baseline_lab_only.pt     # 3. ablation baseline
python evaluate.py --data data                                              # 4. metrics, OOD calibration, figures
python scripts/make_samples.py                                              # 5. demo images
python export_onnx.py                                                       # 6. offline model
python -m pytest -q tests                                                   # 7. unit tests
streamlit run app.py                                                        # 8. launch the app
