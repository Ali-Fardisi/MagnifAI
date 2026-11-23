#!/bin/bash
# Train MagnifAI (CFM) with the paper configuration: 40,000 iterations, about 14 h on one A100 (80 GB).
# Run from the repository root with the environment active:
#   bash scripts/train_cfm.sh /path/to/data
# Checkpoints go to exps/logs/magnifai/. Running the script again continues from the last checkpoint.
# Optional environment variables: CONFIG (default magnifai.yml), EXP (default exps), DOC (run name, default magnifai).
set -euo pipefail
DATA=${1:?usage: bash scripts/train_cfm.sh /path/to/data}
CONFIG=${CONFIG:-magnifai.yml}; EXP=${EXP:-exps}; DOC=${DOC:-magnifai}
RESUME=""
if [[ -f "$EXP/logs/$DOC/checkpoint.pth" ]]; then RESUME="--resume_training"; fi
python main.py --config "$CONFIG" --data_dir "$DATA" --exp "$EXP" --doc "$DOC" --ni $RESUME
