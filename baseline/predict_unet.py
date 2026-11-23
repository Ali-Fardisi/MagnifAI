"""Predict HC from HT with the trained U-Net baseline for the test rows [n_train, n_train + n_test) of the dataset.

Weights: an EMA state dict (e.g. unet_l2_ema_iter4000.pt from train_unet.py, or the released file) or a full
checkpoint from --ckpt-dir (checkpoint_<k>.pth; its EMA weights are used).
Input exactly as in training: concat(zeros, HT/65535) with time 0. Predictions are stored unclipped, float32,
(n_test, 128, 128, 4) in test order; the evaluation clips them to [0, 1] like the MagnifAI medoid.
Usage: python baseline/predict_unet.py --config magnifai.yml --data-dir D --weights W.pt --out pred_test.npy
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from baseline.train_unet import load_config  # noqa: E402
from models.unet import UNetModel  # noqa: E402


def load_weights(path: str, model: torch.nn.Module) -> dict:
    """State dict of the EMA model from an EMA state dict or a full train_unet.py checkpoint."""
    st = torch.load(path, map_location="cpu", weights_only=False)
    if "ema" not in st:
        return st
    sd = dict(st["model"])
    for name, _ in model.named_parameters():   # EMAHelper.ema(): copy the shadow into every trainable parameter
        sd[name] = st["ema"][name]
    return sd


@torch.no_grad()
def predict(model, ht: np.ndarray, device, batch: int = 50) -> np.ndarray:
    out = []
    for i in range(0, len(ht), batch):
        y = torch.from_numpy(np.ascontiguousarray(ht[i:i + batch].transpose(0, 3, 1, 2))).to(device)
        x = torch.cat((torch.zeros_like(y), y), dim=1)
        out.append(model(x, torch.zeros(len(y), device=device)).cpu().numpy().transpose(0, 2, 3, 1))
    return np.concatenate(out).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="magnifai.yml")
    ap.add_argument("--data-dir", default=None, help="folder with crop100x_128.npy (else data.path)")
    ap.add_argument("--weights", required=True, help="EMA state dict or full checkpoint")
    ap.add_argument("--out", required=True, help="output .npy")
    ap.add_argument("--limit", type=int, default=None, help="only the first N test images")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    device = torch.device(args.device)
    config = load_config(args.config, device)
    data_dir = args.data_dir or config.data.path
    n0, n1 = config.data.n_train, config.data.n_train + config.data.n_test
    if args.limit:
        n1 = min(n1, n0 + args.limit)
    ht = np.load(os.path.join(data_dir, "crop100x_128.npy"), mmap_mode="r")[n0:n1].astype(np.float32) / 65535.0

    t0 = time.time()
    model = UNetModel(config).to(device).eval()
    model.load_state_dict(load_weights(args.weights, model))
    pred = predict(model, ht, device)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.save(args.out, pred)
    print(f"predicted {len(pred)} images, range [{pred.min():.3f}, {pred.max():.3f}], {time.time() - t0:.0f}s -> "
          f"{args.out}", flush=True)


if __name__ == "__main__":
    main()
