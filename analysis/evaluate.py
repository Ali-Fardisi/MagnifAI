"""Deterministic and distributional metrics of HT, MagnifAI and the U-Net baseline against the true HC images.

Methods (every prediction clipped to [0, 1]): HT (the input), MagnifAI = the medoid of the samples, the pixel-wise
mean of the samples, and optionally the deterministic U-Net baseline (--baseline, predictions from
baseline/predict_unet.py for all test images, in test order).
  * per image: MSE, SSIM, PSNR and HFER (analysis/metrics.py); summaries: mean ± population SD over images for
    MSE / SSIM / PSNR, geometric mean over images and channels for HFER;
  * FID (analysis/fid.py) over the evaluated images: marginal = HC vs each method; joint = the pairs (HT, HC) vs
    (HT, method), each pair as one image [HT | X]. For MagnifAI the joint FID uses one random non-medoid sample per
    HT image (metrics.random_non_medoid), the marginal FID the medoid; joint "ht" = (HT, HT) vs (HT, HC).
Uses sample_stats.h5 from analysis/sample_stats.py (same test images); FID also reads the sample files.

Outputs in --out: per_image.csv, summary.csv, fid.json (and fid_features.npz).
Usage: python analysis/evaluate.py --data-dir D --stats results/sample_stats/sample_stats.h5 \
           --samples-dir exps/image_samples/samples_iter40000 --baseline pred_test.npy --out results/evaluation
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics import CHANNELS, hfer, random_non_medoid, table1_metrics, to_rgb  # noqa: E402
from sample_stats import load_samples, load_test_split  # noqa: E402


def load_methods(args) -> tuple[np.ndarray, dict, np.ndarray, np.ndarray]:
    with h5py.File(args.stats, "r") as f:
        assert f["done"][:].all(), "sample_stats.h5 is incomplete; finish analysis/sample_stats.py first"
        test_ids, medoid_idx = f["test_id"][:], f["medoid_index"][:]
        methods = {"medoid": f["medoid"][:], "mean": np.clip(f["mean"][:], 0.0, 1.0)}
    ht, hc = load_test_split(args.data_dir, args.n_train, test_ids)
    methods = {"ht": ht, **methods}
    if args.baseline:
        methods["baseline"] = np.clip(np.load(args.baseline, mmap_mode="r")[test_ids], 0.0, 1.0).astype(np.float32)
    return hc, methods, test_ids, medoid_idx


def deterministic(hc: np.ndarray, methods: dict, test_ids: np.ndarray) -> tuple[pd.DataFrame, list]:
    per = {"test_id": test_ids}
    rows = []
    for name, imgs in methods.items():
        m = [table1_metrics(imgs[i], hc[i]) for i in range(len(hc))]
        h = hfer(imgs, hc)                                          # (N, 4)
        for q in ("mse", "ssim", "psnr"):
            per[f"{name}_{q}"] = [d[q] for d in m]
        per[f"{name}_hfer"] = np.exp(np.log(h).mean(axis=1))
        r = {"method": name, "n": len(hc)}
        for q in ("mse", "ssim", "psnr"):
            v = np.array(per[f"{name}_{q}"])
            r[f"{q}_mean"], r[f"{q}_sd"] = float(v.mean()), float(v.std(ddof=0))
        r["hfer_geomean"] = float(np.exp(np.log(h).mean()))
        r.update({f"hfer_{c}": float(np.exp(np.log(h[:, j]).mean())) for j, c in enumerate(CHANNELS)})
        rows.append(r)
        print(f"  {name}: MSE {r['mse_mean']:.4f} ± {r['mse_sd']:.4f}, SSIM {r['ssim_mean']:.4f} ± {r['ssim_sd']:.4f}, "
              f"PSNR {r['psnr_mean']:.4f} ± {r['psnr_sd']:.4f}, HFER {r['hfer_geomean']:.3f}", flush=True)
    return pd.DataFrame(per), rows


def fid_all(args, hc, methods, test_ids, medoid_idx) -> dict:
    from fid import InceptionFeatures, bootstrap_fid, fid, pair_canvas
    draw = random_non_medoid(medoid_idx, seed=args.fid_seed)
    sample = np.stack([np.clip(load_samples(args.samples_dir, int(t), args.tag)[d], 0.0, 1.0)
                       for t, d in zip(test_ids, draw)])
    net = InceptionFeatures(device=args.device, batch_size=16)
    rgb = {k: to_rgb(v) for k, v in methods.items()}
    rgb["hc"], rgb["sample"] = to_rgb(hc), to_rgb(sample)
    feats = {f"m_{k}": net(v) for k, v in rgb.items()}
    joint = ["hc", "ht", "sample", "medoid"] + (["baseline"] if "baseline" in methods else [])
    feats.update({f"j_{k}": net(pair_canvas(rgb["ht"], rgb[k])) for k in joint})
    np.savez(os.path.join(args.out, "fid_features.npz"), **feats)
    res = {"n_images": int(len(hc)), "joint_sample_index": [int(d) for d in draw], "marginal": {}, "joint": {}}
    def one(a, b):
        return {"fid": fid(a, b), **(bootstrap_fid(a, b, n_boot=args.n_boot) if args.n_boot > 0 else {})}
    for k in rgb:
        if k != "hc":
            res["marginal"][k] = one(feats["m_hc"], feats[f"m_{k}"])
    for k in joint[1:]:
        res["joint"][k] = one(feats["j_hc"], feats[f"j_{k}"])
    for kind in ("marginal", "joint"):
        print(f"  FID {kind}: " + ", ".join(f"{k} {v['fid']:.2f}" for k, v in res[kind].items()), flush=True)
    with open(os.path.join(args.out, "fid.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True, help="folder with crop400x.npy and crop100x_128.npy")
    ap.add_argument("--stats", required=True, help="sample_stats.h5 from analysis/sample_stats.py")
    ap.add_argument("--samples-dir", default=None, help="output folder of main.py --sample (needed for FID)")
    ap.add_argument("--baseline", default=None, help="U-Net predictions for all test images (.npy, test order)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="40000", help="checkpoint tag in the sample file names (chpt<tag>)")
    ap.add_argument("--n-train", type=int, default=24000, help="first test row = n_train")
    ap.add_argument("--no-fid", action="store_true")
    ap.add_argument("--fid-seed", type=int, default=42)
    ap.add_argument("--n-boot", type=int, default=200, help="bootstrap replicates for the FID confidence intervals (0 = none)")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    hc, methods, test_ids, medoid_idx = load_methods(args)
    print(f"{len(test_ids)} test images; methods: {', '.join(methods)}", flush=True)
    per, rows = deterministic(hc, methods, test_ids)
    per.to_csv(os.path.join(args.out, "per_image.csv"), index=False)
    summary = pd.DataFrame(rows)
    if not args.no_fid:
        assert args.samples_dir, "--samples-dir is needed for the joint FID (one random sample per image)"
        res = fid_all(args, hc, methods, test_ids, medoid_idx)
        summary["fid_marginal"] = summary.method.map(lambda m: res["marginal"].get(m, {}).get("fid", np.nan))
        summary["fid_joint"] = summary.method.map(lambda m: res["joint"].get(m, {}).get("fid", np.nan))
        if "sample" in res["joint"]:
            summary.loc[summary.method == "medoid", "fid_joint_one_sample"] = res["joint"]["sample"]["fid"]
    summary.to_csv(os.path.join(args.out, "summary.csv"), index=False)
    print(f"done in {time.time() - t0:.0f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
