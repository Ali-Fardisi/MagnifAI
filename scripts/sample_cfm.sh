#!/bin/bash
# Draw 100 samples for each test image with the paper configuration (about 1 min per image on one A100).
# Run from the repository root with the environment active:
#   bash scripts/sample_cfm.sh /path/to/data [/path/to/magnifai_cfm_ema_iter40000.pt]
# Without a weights file, the checkpoint exps/logs/magnifai/checkpoint_40000.pth from scripts/train_cfm.sh is used.
# Samples go to exps/image_samples/samples_iter40000/. To split the test set over several GPUs, give each run a range
# of test images [START, END) (0-based); all runs write into the same folder:
#   START=0 END=500 bash scripts/sample_cfm.sh /path/to/data weights.pt
#   START=500 END=1000 bash scripts/sample_cfm.sh /path/to/data weights.pt
# Optional environment variables: START, END (default: all test images), CONFIG (default magnifai.yml), EXP (default
# exps), DOC (training run name, default magnifai), OUT (sample folder name, default samples_iter40000).
set -euo pipefail
DATA=${1:?usage: bash scripts/sample_cfm.sh /path/to/data [weights.pt]}
CKPT=${2:-}
CONFIG=${CONFIG:-magnifai.yml}; EXP=${EXP:-exps}; DOC=${DOC:-magnifai}; OUT=${OUT:-samples_iter40000}
START=${START:-}; END=${END:-}
python main.py --sample --config "$CONFIG" --data_dir "$DATA" --exp "$EXP" --doc "$DOC" --ni -i "$OUT" \
  ${START:+--start "$START"} ${END:+--end "$END"} ${CKPT:+--ckpt "$CKPT"}
