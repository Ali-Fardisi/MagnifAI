"""Statistics of the generated samples for each test HT image (definitions in analysis/metrics.py).

For each test image k (0-based row in the test split; sample file samples_condition<k+1>_chpt<tag>.pth from main.py):
  * medoid index (Eq. 5, on the unclipped samples) and the medoid clipped to [0, 1] (the MagnifAI prediction);
  * pixel-wise mean of the samples (unclipped) and the MC-RMSD map (deviation from the unclipped medoid);
  * coverage of the central 95 % interval of the unclipped samples, per channel;
  * Pearson r between the channel-averaged MC-RMSD map and the channel-averaged |medoid - HC| map.

Outputs in --out: sample_stats.h5 (the maps, for analysis/evaluate.py), per_image.csv, summary.json
(coverage pooled over all pixel values of all images, overall and per channel; r as mean ± sample SD over images).
Restartable: finished images are flagged in sample_stats.h5 and skipped when the script is run again.

Usage: python analysis/sample_stats.py --data-dir D --samples-dir exps/image_samples/samples_iter40000 \
           --out results/sample_stats [--test-ids ids.txt] [--tag 40000]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import h5py
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics import CHANNELS, coverage_hits, mc_rmsd, medoid_index, safe_pearson  # noqa: E402


def load_test_split(data_dir: str, n_train: int, test_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """HT and HC images of the given test rows, float32 in [0, 1], (N, 128, 128, 4)."""
    rows = n_train + np.asarray(test_ids)
    ht = np.load(os.path.join(data_dir, "crop100x_128.npy"), mmap_mode="r")[rows].astype(np.float32) / 65535.0
    hc = np.load(os.path.join(data_dir, "crop400x.npy"), mmap_mode="r")[rows].astype(np.float32) / 65535.0
    return ht, hc


def read_test_ids(path: str | None, n_test: int) -> np.ndarray:
    """0-based test rows from a text file (one per line), or all n_test test images."""
    if path is None:
        return np.arange(n_test)
    ids = np.loadtxt(path, dtype=np.int64, ndmin=1)
    assert ids.min() >= 0 and ids.max() < n_test, "test ids must be 0-based rows of the test split"
    return ids


def load_samples(samples_dir: str, test_id: int, tag) -> np.ndarray:
    """The generated samples for one test image, unclipped float32, (K, 128, 128, 4)."""
    s = torch.load(os.path.join(samples_dir, f"samples_condition{test_id + 1}_chpt{tag}.pth"), map_location="cpu",
                   weights_only=True).numpy()
    return np.ascontiguousarray(s.transpose(0, 2, 3, 1))


def process(samples: np.ndarray, hc: np.ndarray) -> dict:
    i_med = medoid_index(samples)
    medoid = np.clip(samples[i_med], 0.0, 1.0)
    mcr = mc_rmsd(samples, samples[i_med]).astype(np.float32)
    err = np.abs(medoid - hc).mean(axis=-1)
    hits, n = coverage_hits(samples, hc)
    return {"medoid_index": i_med, "medoid": medoid, "mean": samples.mean(axis=0).astype(np.float32),
            "mcrmsd": mcr, "r": safe_pearson(mcr.mean(axis=-1), err), "hits": hits, "n": n}


def open_store(path: str, test_ids: np.ndarray, shape) -> h5py.File:
    f = h5py.File(path, "a")
    if "done" in f:
        assert np.array_equal(f["test_id"][:], test_ids), f"{path} was made for other test ids"
        return f
    n = len(test_ids)
    img = dict(shape=(n, *shape), dtype="f4", chunks=(1, *shape), compression="lzf")
    for k in ("medoid", "mean", "mcrmsd"):
        f.create_dataset(k, **img)
    f.create_dataset("test_id", data=test_ids)
    f.create_dataset("medoid_index", shape=(n,), dtype="i8")
    f.create_dataset("coverage_hits", shape=(n, shape[-1]), dtype="i8")
    f.create_dataset("n_values", shape=(n, shape[-1]), dtype="i8")
    f.create_dataset("r", shape=(n,), dtype="f8", fillvalue=np.nan)
    f.create_dataset("done", shape=(n,), dtype="bool")
    f.attrs["description"] = ("medoid clipped to [0, 1]; mean and mcrmsd from the unclipped samples; rows follow "
                              "test_id (0-based rows of the test split)")
    return f


def summarize(f: h5py.File, out: str) -> dict:
    df = pd.DataFrame({"test_id": f["test_id"][:], "medoid_index": f["medoid_index"][:], "r": f["r"][:],
                       "mcrmsd_mean": f["mcrmsd"][:].mean(axis=(1, 2, 3))})
    hits, n = f["coverage_hits"][:], f["n_values"][:]
    for j, c in enumerate(CHANNELS):
        df[f"coverage_{c}"] = hits[:, j] / n[:, j]
    df.to_csv(os.path.join(out, "per_image.csv"), index=False)
    r = df.r.dropna()
    hs, ns = hits.sum(axis=0), n.sum(axis=0)
    s = {"n_images": int(len(df)),
         "coverage95": {"overall": float(hs.sum() / ns.sum()), "n_values": int(ns.sum()),
                        **{c: float(hs[j] / ns[j]) for j, c in enumerate(CHANNELS)}},
         "uncertainty_error_r": {"mean": float(r.mean()), "sd_sample": float(r.std(ddof=1)), "n_valid": int(r.size)},
         "mcrmsd_mean": float(df.mcrmsd_mean.mean())}
    with open(os.path.join(out, "summary.json"), "w") as fh:
        json.dump(s, fh, indent=2)
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True, help="folder with crop400x.npy and crop100x_128.npy")
    ap.add_argument("--samples-dir", required=True, help="output folder of main.py --sample")
    ap.add_argument("--out", required=True)
    ap.add_argument("--test-ids", default=None, help="text file of 0-based test rows to use (default: all)")
    ap.add_argument("--tag", default="40000", help="checkpoint tag in the sample file names (chpt<tag>)")
    ap.add_argument("--n-train", type=int, default=24000, help="first test row = n_train")
    ap.add_argument("--n-test", type=int, default=1000)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    test_ids = read_test_ids(args.test_ids, args.n_test)
    _, hc_all = load_test_split(args.data_dir, args.n_train, test_ids)
    t0 = time.time()
    with open_store(os.path.join(args.out, "sample_stats.h5"), test_ids, hc_all.shape[1:]) as f:
        todo = [i for i in range(len(test_ids)) if not f["done"][i]]
        print(f"{len(test_ids)} test images, {len(test_ids) - len(todo)} already done", flush=True)
        for j, i in enumerate(todo):
            r = process(load_samples(args.samples_dir, int(test_ids[i]), args.tag), hc_all[i])
            for k in ("medoid", "mean", "mcrmsd", "medoid_index", "r"):
                f[k][i] = r[k]
            f["coverage_hits"][i], f["n_values"][i] = r["hits"], r["n"]
            f["done"][i] = True
            if j % 25 == 0 or j == len(todo) - 1:
                f.flush()
                print(f"  {i + 1}/{len(test_ids)}  {time.time() - t0:.0f}s", flush=True)
        s = summarize(f, args.out)
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
