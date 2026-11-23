"""Write a tiny synthetic dataset in the expected format (crop400x.npy = HC, crop100x_128.npy = HT; uint16, N x S x S x 4):
smooth random blobs, HT = a blurred, brighter copy of HC. For the smoke test only; it is not microscopy data."""
import argparse
import os

import numpy as np
from scipy.ndimage import gaussian_filter

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--n", type=int, default=20)
ap.add_argument("--size", type=int, default=32)
args = ap.parse_args()
rng = np.random.default_rng(0)
hc = gaussian_filter(rng.random((args.n, args.size, args.size, 4)), sigma=(0, 2, 2, 0))
hc = (hc - hc.min()) / (hc.max() - hc.min())
ht = np.clip(1.5 * gaussian_filter(hc, sigma=(0, 2, 2, 0)), 0, 1)
os.makedirs(args.out, exist_ok=True)
np.save(os.path.join(args.out, "crop400x.npy"), (hc * 65535).astype(np.uint16))
np.save(os.path.join(args.out, "crop100x_128.npy"), (ht * 65535).astype(np.uint16))
print(f"wrote {args.n} synthetic pairs of {args.size} x {args.size} x 4 to {args.out}")
