"""Metric definitions used in the paper (images are float arrays (H, W, 4) in [0, 1], channels DAPI, CK, CD45/CD31, VIM).

Deterministic (one image vs the true HC image):
  * MSE and PSNR on the full 4-channel array; SSIM per channel, averaged (scikit-image defaults: 7 x 7 uniform window,
    K1 = 0.01, K2 = 0.03); data_range = max - min of the HC image over all channels (1 if constant).
  * HFER (sharpness): fraction of spectral power above the HT Nyquist frequency, relative to the same fraction in
    the HC image, per channel; Hann window, mean removed.
From the K = 100 samples of one HT image:
  * medoid: the sample minimizing the sum of squared Euclidean distances to all samples (Methods, Eq. 5);
  * MC-RMSD: per pixel and channel, the RMS deviation of the K samples from the medoid;
  * coverage: whether the HC value lies in the central 95 % interval (2.5th-97.5th percentile) of the samples;
  * uncertainty-error correlation: Pearson r between the channel-averaged MC-RMSD map and the channel-averaged
    |medoid - HC| map over all pixels.
"""
from __future__ import annotations

import random

import numpy as np
from scipy.stats import pearsonr
from skimage.metrics import mean_squared_error, peak_signal_noise_ratio, structural_similarity

CHANNELS = ("DAPI", "CK", "CD45", "VIM")
UM_PER_PX = 0.17                        # pixel size of the 128 x 128 grid (HC)
HT_UM_PER_PX = 0.59                     # pixel size of the HT acquisition
F_CUT = UM_PER_PX / (2 * HT_UM_PER_PX)  # HT Nyquist frequency in cycles per pixel of the 128-px grid


def to_rgb(img: np.ndarray) -> np.ndarray:
    """RGB composite used for FID: R = CK + VIM, G = CD45/CD31 + VIM, B = DAPI + VIM, clipped to [0, 1]."""
    r = img[..., 1] + img[..., 3]
    g = img[..., 2] + img[..., 3]
    b = img[..., 0] + img[..., 3]
    return np.clip(np.stack([r, g, b], axis=-1), 0.0, 1.0)


def table1_metrics(pred: np.ndarray, hc: np.ndarray) -> dict:
    """MSE, SSIM and PSNR of one prediction against the HC image (float32 inputs)."""
    data_range = float(hc.max() - hc.min())
    if data_range == 0:
        data_range = 1.0
    return {
        "mse": float(mean_squared_error(pred, hc)),
        "ssim": float(structural_similarity(pred, hc, channel_axis=-1, data_range=data_range)),
        "psnr": float(peak_signal_noise_ratio(hc, pred, data_range=data_range)),
    }


def pairwise_sq_dist(samples: np.ndarray) -> np.ndarray:
    """K x K matrix of squared Euclidean distances between flattened samples (float64)."""
    x = samples.reshape(len(samples), -1).astype(np.float64)
    g = x @ x.T
    n = np.diag(g)
    return np.maximum(n[:, None] + n[None, :] - 2.0 * g, 0.0)


def medoid_index(samples: np.ndarray) -> int:
    """argmin_k sum_j ||x_k - x_j||^2 over the (unclipped) samples."""
    return int(np.argmin(pairwise_sq_dist(samples).sum(axis=1)))


def mc_rmsd(samples: np.ndarray, medoid: np.ndarray) -> np.ndarray:
    """Medoid-centred RMSD per pixel and channel: sqrt(mean_k (x_k - medoid)^2) over all K samples."""
    return np.sqrt(np.mean((samples.astype(np.float64) - medoid[None].astype(np.float64)) ** 2, axis=0))


def coverage_hits(samples: np.ndarray, truth: np.ndarray, level: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
    """Per channel: number of HC values inside the central ``level`` interval of the samples, and number of values."""
    x = samples.astype(np.float64)
    a = (1.0 - level) / 2
    lower = np.quantile(x, a, axis=0, method="linear")
    upper = np.quantile(x, 1.0 - a, axis=0, method="linear")
    y = truth.astype(np.float64)
    hits = ((y >= lower) & (y <= upper)).reshape(-1, truth.shape[-1]).sum(axis=0)
    return hits, np.full(truth.shape[-1], y.shape[0] * y.shape[1], dtype=np.int64)


def safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson r over finite pixels; NaN if either map is constant."""
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if a.size < 3 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(pearsonr(a, b)[0])


def hf_energy(imgs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(power above F_CUT, total power) per image and channel (Hann-windowed, mean-subtracted), each (N, C)."""
    n = imgs.shape[1]
    w = np.outer(np.hanning(n), np.hanning(n))
    f = np.fft.fftfreq(n)
    hf = np.sqrt(f[:, None] ** 2 + f[None, :] ** 2) > F_CUT
    x = imgs.astype(np.float64)
    x = (x - x.mean(axis=(1, 2), keepdims=True)) * w[None, :, :, None]
    p = np.abs(np.fft.fft2(x, axes=(1, 2))) ** 2
    return p[:, hf, :].sum(axis=1), p.sum(axis=(1, 2))


def hfer(imgs: np.ndarray, hc: np.ndarray) -> np.ndarray:
    """HFER per image and channel, (N, C): high-frequency fraction of the image / that of the paired HC image."""
    hf, tot = hf_energy(imgs)
    hf_hc, tot_hc = hf_energy(hc)
    return (hf / tot) / (hf_hc / tot_hc)


def random_non_medoid(medoid_indices, n_samples: int = 100, seed: int = 42) -> list[int]:
    """One random sample per HT image other than its medoid, for the joint FID: Python's random generator seeded once
    with ``seed``, then, for each image in order, random.sample(non-medoid indices, 3), of which the first is used (the
    rule of the paper's code; there, other code in the same loop also drew from the generator, so the paper's draws
    differ from these after the first images). The joint FID hardly depends on the draw: 11.32 ± 0.06 over 10
    independent draws of one sample per image, against 11.43 for the paper's draw."""
    random.seed(seed)
    return [random.sample([j for j in range(n_samples) if j != m], 3)[0] for m in medoid_indices]
