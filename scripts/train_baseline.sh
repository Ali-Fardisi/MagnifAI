#!/bin/bash
# Deterministic U-Net baseline as in the paper: (1) validation run on a split of the training set to choose the number
# of iterations, (2) final model on all training pairs for that number, (3) predictions for the test images.
# Run from the repository root with the environment active:
#   bash scripts/train_baseline.sh /path/to/data
# Outputs in exps/baseline/: unet_l2_val/ (validation run), unet_l2/ (final weights and pred_test.npy).
# Optional environment variables: CONFIG (default magnifai.yml), EXP (default exps).
set -euo pipefail
DATA=${1:?usage: bash scripts/train_baseline.sh /path/to/data}
CONFIG=${CONFIG:-magnifai.yml}; EXP=${EXP:-exps}
python baseline/train_unet.py --config "$CONFIG" --data-dir "$DATA" --iters 40000 \
  --val 23000:24000 --val-every 500 --patience 10000 --out-dir "$EXP/baseline/unet_l2_val"
BEST=$(python -c "import json; print(json.load(open('$EXP/baseline/unet_l2_val/train_meta_iter40000.json'))['validation']['best_step'])")
echo "best validation step: $BEST"
python baseline/train_unet.py --config "$CONFIG" --data-dir "$DATA" --iters "$BEST" --out-dir "$EXP/baseline/unet_l2"
python baseline/predict_unet.py --config "$CONFIG" --data-dir "$DATA" \
  --weights "$EXP/baseline/unet_l2/unet_l2_ema_iter$BEST.pt" --out "$EXP/baseline/unet_l2/pred_test.npy"
