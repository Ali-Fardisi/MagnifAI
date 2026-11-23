"""Build the paper U-Net from configs/magnifai.yml and run one forward pass on a random 128 x 128 input (CPU)."""
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from baseline.train_unet import load_config  # noqa: E402
from models.unet import UNetModel  # noqa: E402

config = load_config("magnifai.yml", torch.device("cpu"))
model = UNetModel(config).eval()
n = sum(p.numel() for p in model.parameters())
with torch.no_grad():
    out = model(torch.randn(1, 8, 128, 128), torch.rand(1))
assert out.shape == (1, 4, 128, 128), out.shape
print(f"paper U-Net: {n:,} parameters, output {tuple(out.shape)}")
