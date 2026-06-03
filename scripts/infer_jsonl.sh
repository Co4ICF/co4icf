#!/bin/env bash

source ~/.bashrc

cd /mnt/shared/Learning/Documents/2025Au/高级专业研修课/icfcode/icf_ml_framework_

conda activate icf_ml

TIMES=("19-36-31" "21-09-17" "22-36-52")

for TIME in "${TIMES[@]}"; do
    python src/dnn/infer/infer_jsonl.py \
    --config /mnt/shared/Learning/Documents/2025Au/高级专业研修课/icfcode/icf_ml_framework_/ckpts/mlp/2026-01-28/${TIME}/.hydra/config.yaml \
    --database /mnt/shared/Learning/Documents/2025Au/高级专业研修课/icfcode/icf_ml_framework_/data/simu/5000.jsonl \
    --checkpoint /mnt/shared/Learning/Documents/2025Au/高级专业研修课/icfcode/icf_ml_framework_/ckpts/mlp/2026-01-28/${TIME}/best_model.pth \
    --out_dir /mnt/shared/Learning/Documents/2025Au/高级专业研修课/icfcode/icf_ml_framework_/outputs/infer/${TIME} \
    --n_samples 10
done