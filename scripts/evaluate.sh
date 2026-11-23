#!/bin/bash
# Evaluation: statistics of the samples (medoid, mean, MC-RMSD, coverage, uncertainty-error correlation), then MSE,
# SSIM, PSNR, HFER and FID of HT, MagnifAI, the sample mean and, if given, the U-Net baseline (GPU recommended for FID).
# Run from the repository root with the environment active:
#   bash scripts/evaluate.sh /path/to/data exps/image_samples/samples_iter40000 [exps/baseline/unet_l2/pred_test.npy]
# Results go to results/sample_stats/ and results/evaluation/.
# Optional environment variables: IDS (text file of 0-based test rows to evaluate; default all), OUT (default results).
set -euo pipefail
DATA=${1:?usage: bash scripts/evaluate.sh /path/to/data samples_dir [baseline_pred.npy]}
SAMPLES=${2:?usage: bash scripts/evaluate.sh /path/to/data samples_dir [baseline_pred.npy]}
BASELINE=${3:-}
OUT=${OUT:-results}; IDS=${IDS:-}
python analysis/sample_stats.py --data-dir "$DATA" --samples-dir "$SAMPLES" --out "$OUT/sample_stats" \
  ${IDS:+--test-ids "$IDS"}
python analysis/evaluate.py --data-dir "$DATA" --stats "$OUT/sample_stats/sample_stats.h5" --samples-dir "$SAMPLES" \
  --out "$OUT/evaluation" ${BASELINE:+--baseline "$BASELINE"}
