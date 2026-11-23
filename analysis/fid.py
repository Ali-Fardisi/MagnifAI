"""Frechet Inception Distance (FID) as in the paper, plus a paired bootstrap over test images.

torchvision Inception-V3 (IMAGENET1K_V1 weights, aux_logits=True, transform_input=False, fc = Identity) → 2048-d
pooled features; inputs are RGB composites in [0, 1] (metrics.to_rgb), bilinearly resized to 299×299
(align_corners=False) and ImageNet-normalized. Gaussian fit with covariance + 1e-6·I; scipy sqrtm, real part.
Joint distributions: HT and HC composites concatenated horizontally (128×256) before resizing.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import linalg
from torchvision import models

EPS = 1e-6


class InceptionFeatures:
    def __init__(self, device: str | None = None, batch_size: int = 16, image_size: int = 299):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # full float32 arithmetic: TF32 (the PyTorch default for convolutions on Ampere and newer GPUs) changes the
        # features by ~0.5 % and the FID values by up to ~0.15
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        self.batch_size = batch_size
        self.image_size = image_size
        m = models.inception_v3(weights=models.Inception_V3_Weights.DEFAULT, aux_logits=True, transform_input=False)
        m.fc = nn.Identity()
        self.model = m.to(self.device).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        """rgb: (N,H,W,3) float in [0,1] → (N,2048) float64."""
        feats = []
        for i in range(0, len(rgb), self.batch_size):
            b = torch.from_numpy(np.ascontiguousarray(rgb[i:i + self.batch_size])).float().to(self.device)
            b = F.interpolate(b.permute(0, 3, 1, 2), size=(self.image_size, self.image_size), mode="bilinear",
                              align_corners=False)
            feats.append(self.model((b - self.mean) / self.std).cpu().numpy())
        return np.concatenate(feats).astype(np.float64)


def pair_canvas(rgb_a: np.ndarray, rgb_b: np.ndarray) -> np.ndarray:
    """Horizontal concatenation [A | B] of RGB composites, (N,H,2W,3)."""
    return np.concatenate([rgb_a, rgb_b], axis=2)


def gaussian(feat: np.ndarray):
    return feat.mean(axis=0), np.cov(feat, rowvar=False) + np.eye(feat.shape[1]) * EPS


def fid_from_stats(mu1, s1, mu2, s2) -> float:
    covmean, _ = linalg.sqrtm(s1 @ s2, disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float((mu1 - mu2) @ (mu1 - mu2) + np.trace(s1 + s2 - 2.0 * covmean))


def fid(feat1: np.ndarray, feat2: np.ndarray) -> float:
    return fid_from_stats(*gaussian(feat1), *gaussian(feat2))


def fid_fast(feat1: np.ndarray, feat2: np.ndarray) -> float:
    """Same quantity via eigenvalues: tr sqrt(S1 S2) = sum sqrt(eig(S1 S2)) (used only for bootstrap replicates)."""
    mu1, s1 = gaussian(feat1)
    mu2, s2 = gaussian(feat2)
    ev = np.linalg.eigvals(s1 @ s2)
    tr_covmean = np.sqrt(np.clip(ev.real, 0, None)).sum()
    return float((mu1 - mu2) @ (mu1 - mu2) + np.trace(s1) + np.trace(s2) - 2.0 * tr_covmean)


def bootstrap_fid(feat1: np.ndarray, feat2: np.ndarray, n_boot: int = 200, seed: int = 0) -> dict:
    """Paired bootstrap over test cases (rows of feat1 and feat2 belong to the same case)."""
    rng = np.random.default_rng(seed)
    n = len(feat1)
    vals = np.array([fid_fast(feat1[i], feat2[i]) for i in (rng.integers(0, n, n) for _ in range(n_boot))])
    return {"boot_mean": float(vals.mean()), "boot_sd": float(vals.std(ddof=1)),
            "ci95_low": float(np.percentile(vals, 2.5)), "ci95_high": float(np.percentile(vals, 97.5)),
            "n_boot": n_boot}
