#!/bin/bash
# Smoke test on tiny synthetic data (CPU, a few minutes): CFM training with snapshot sampling, sampling from the
# checkpoint and from extracted EMA weights, the U-Net baseline (validation mode, then final), its predictions, the
# analysis scripts (sample statistics and metrics; FID is not run here), and one forward pass of the full-size
# paper U-Net. Run from the repository root: bash tests/smoke_test.sh [workdir]
set -euo pipefail
W=${1:-$(mktemp -d)}
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
echo "work dir: $W"
python tests/make_synthetic_data.py "$W/data" --n 20 --size 32

export CONFIG=configs/smoke_test.yml EXP="$W/exps" DOC=smoke
bash scripts/train_cfm.sh "$W/data"
test -f "$W/exps/logs/smoke/checkpoint_200.pth"
test -f "$W/exps/logs/smoke/samples/samples_100.pth"
grep -q "test_loss" "$W/exps/logs/smoke/stdout.txt"

OUT=from_ckpt bash scripts/sample_cfm.sh "$W/data"
python tools/extract_ema_weights.py "$W/exps/logs/smoke/checkpoint_200.pth" "$W/ema_200.pt"
OUT=from_ema bash scripts/sample_cfm.sh "$W/data" "$W/ema_200.pt"
# a checkpoint as written by multi-GPU (DataParallel) training: parameter names start with "module."
python -c "import sys, torch; s = torch.load(sys.argv[1], weights_only=False); s[0] = {'module.' + k: v for k, v in s[0].items()}; torch.save(s, sys.argv[2])" \
  "$W/exps/logs/smoke/checkpoint_200.pth" "$W/checkpoint_200_multigpu.pth"
OUT=from_multigpu bash scripts/sample_cfm.sh "$W/data" "$W/checkpoint_200_multigpu.pth"
# test-image ranges written into one folder: image 2 first, then image 1 (which must not delete image 2)
OUT=ranged START=1 END=2 bash scripts/sample_cfm.sh "$W/data"
OUT=ranged START=0 END=1 bash scripts/sample_cfm.sh "$W/data"
unset CONFIG EXP DOC
python - "$W" <<'PY'
import sys, torch
W = sys.argv[1]
S = f"{W}/exps/image_samples"
for k in (1, 2):
    a = torch.load(f"{S}/from_ckpt/samples_condition{k}_chpt200.pth", weights_only=True)
    b = torch.load(f"{S}/from_ema/samples_condition{k}_chpt200.pth", weights_only=True)
    assert a.shape == (4, 4, 32, 32), a.shape
    assert torch.isfinite(a).all()
    assert torch.allclose(a, b, atol=1e-5), "checkpoint and extracted EMA weights give different samples"
    m = torch.load(f"{S}/from_multigpu/samples_condition{k}_chpt200.pth", weights_only=True)
    assert torch.equal(a, m), "multi-GPU checkpoint gives different samples"
r = torch.load(f"{S}/ranged/samples_condition1_chpt200.pth", weights_only=True)
assert torch.allclose(r, torch.load(f"{S}/from_ckpt/samples_condition1_chpt200.pth", weights_only=True))
assert torch.load(f"{S}/ranged/samples_condition2_chpt200.pth", weights_only=True).shape == (4, 4, 32, 32)
print("sampling: shapes OK, finite, checkpoint == extracted EMA weights == multi-GPU checkpoint, test-image ranges OK")
PY
python - <<'PY'
import torch
from models import adaptive_sampler
class BlowUp(torch.nn.Module):   # dx/dt = 1 / (0.5 - t)^2 diverges at t = 0.5, so the ODE solver must fail
    def forward(self, x, t):
        return torch.ones_like(x[:, :4]) / (0.5 - t.view(-1)[0]) ** 2
try:
    adaptive_sampler(torch.randn(2, 4, 8, 8), torch.zeros(1, 4, 8, 8), BlowUp(), 5, final_only=True)
except RuntimeError as e:
    print("ODE failure reported:", e)
else:
    raise SystemExit("a failed ODE integration was not reported")
PY

python baseline/train_unet.py --config configs/smoke_test.yml --data-dir "$W/data" --out-dir "$W/baseline_val" \
  --iters 40 --batch 4 --snapshot 20 --log-every 10 --val 12:16 --val-every 10 --patience 0
python baseline/train_unet.py --config configs/smoke_test.yml --data-dir "$W/data" --out-dir "$W/baseline" \
  --iters 20 --batch 4 --snapshot 10 --log-every 10
python baseline/predict_unet.py --config configs/smoke_test.yml --data-dir "$W/data" \
  --weights "$W/baseline/unet_l2_ema_iter20.pt" --out "$W/baseline/pred_test.npy"
python -c "import numpy as np; p = np.load('$W/baseline/pred_test.npy'); assert p.shape == (4, 32, 32, 4), p.shape; print('baseline predictions', p.shape)"

printf "0\n1\n" > "$W/test_ids.txt"
python analysis/sample_stats.py --data-dir "$W/data" --samples-dir "$W/exps/image_samples/from_ckpt" --tag 200 \
  --n-train 16 --n-test 4 --test-ids "$W/test_ids.txt" --out "$W/analysis/stats"
python analysis/evaluate.py --data-dir "$W/data" --stats "$W/analysis/stats/sample_stats.h5" --n-train 16 \
  --baseline "$W/baseline/pred_test.npy" --out "$W/analysis/eval" --no-fid
python -c "import pandas as pd; s = pd.read_csv('$W/analysis/eval/summary.csv'); assert list(s.method) == ['ht', 'medoid', 'mean', 'baseline'] and s.notna().all().all(); print('analysis summary OK')"

python tests/check_paper_model.py
echo "SMOKE TEST PASSED"
