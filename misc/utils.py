"""Diagnostic plots written during training and sampling (loss curves, snapshot error, sample previews)."""
import glob
import os
import re

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402


def plot_log_loss(log_path, test=None, log_scale=True, save_path=None):
    """Parse the training log (stdout.txt) and plot the training (or, with ``test``, the held-out) loss vs step."""
    if not os.path.exists(log_path):
        raise FileNotFoundError(f"Log file not found: {log_path}")

    if test is not None:
        pattern = re.compile(r"step:\s*(\d+),\s*test_loss:\s*([\d\.eE+-]+)")
    else:
        pattern = re.compile(r"step:\s*(\d+),\s*loss:\s*([\d\.eE+-]+)")

    steps, losses = [], []
    with open(log_path, "r") as f:
        for line in f:
            match = pattern.search(line)
            if match:
                steps.append(int(match.group(1)))
                losses.append(float(match.group(2)))

    if not steps:
        print("No 'step' and 'loss' entries found in the log.")
        return

    plt.figure(figsize=(8, 5))
    plt.plot(np.array(steps), np.array(losses), marker='o', linestyle='-')
    if log_scale:
        plt.yscale('log')
    plt.xlabel('Step')
    plt.ylabel('Loss' + (' (log scale)' if log_scale else ''))
    plt.title(f'{"test" if test is not None else "training"} Loss')
    plt.grid(True, which="both", ls="--", lw=0.5)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300)
        print(f"Plot saved to: {save_path}")
    plt.close()


def plot_condition_target_samples(condition_img, target_img, mean_img, var_img, chosen_samples,
                                  save_path, title=None, cmap='gray'):
    """Per channel: condition (HT), sample mean, sample variance, target (HC), then the chosen samples.
    Inputs are (C, H, W) arrays or tensors; chosen_samples is (k, C, H, W)."""
    def to_np(x):
        if torch.is_tensor(x):
            return x.cpu().numpy()
        return np.array(x)
    condition_img = to_np(condition_img)
    target_img = to_np(target_img)
    mean_img = to_np(mean_img)
    var_img = to_np(var_img)
    chosen_samples = to_np(chosen_samples)

    n_channels = condition_img.shape[0]
    k = chosen_samples.shape[0]
    cols = 4 + k
    fig, axs = plt.subplots(n_channels, cols, figsize=(3 * cols, 3 * n_channels))
    if n_channels == 1:
        axs = axs[None, :]

    for ch in range(n_channels):
        imgs = [
            (condition_img[ch], f"Condition (ch{ch})"),
            (mean_img[ch], f"Mean (ch{ch})"),
            (var_img[ch], f"Var (ch{ch})"),
            (target_img[ch], f"Target (ch{ch})"),
        ]
        for col_idx, (img, t) in enumerate(imgs):
            im = axs[ch, col_idx].imshow(img, cmap=cmap)
            axs[ch, col_idx].set_title(t)
            axs[ch, col_idx].axis('off')
            plt.colorbar(im, ax=axs[ch, col_idx], fraction=0.046, pad=0.04)
        for i in range(k):
            im = axs[ch, 4 + i].imshow(chosen_samples[i, ch], cmap=cmap)
            axs[ch, 4 + i].set_title(f"Sample {i + 1} (ch{ch})")
            axs[ch, 4 + i].axis('off')
            plt.colorbar(im, ax=axs[ch, 4 + i], fraction=0.046, pad=0.04)

    if title:
        plt.suptitle(title, fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def evaluate_snapshot_sampling_error(target, samples_dir):
    """Mean Frobenius distance between the control image and its snapshot samples, for every saved snapshot."""
    target = np.squeeze(np.load(target))
    sample_files = sorted(glob.glob(f"{samples_dir}/samples_*.pth"),
                          key=lambda p: int(p.rsplit("_", 1)[1].rsplit(".", 1)[0]))
    chkpts, mean_fro_norms = [], []
    for path in sample_files:
        chkpts.append(int(path.rsplit("_", 1)[1].rsplit(".", 1)[0]))
        samples = np.squeeze(torch.load(path, weights_only=True).numpy())
        mean_fro_norms.append(np.mean([np.linalg.norm(target - s) for s in samples]))
    plt.figure(figsize=(8, 5))
    plt.plot(chkpts, mean_fro_norms, '.-')
    plt.xlabel('Checkpoint')
    plt.ylabel('Mismatch Loss')
    plt.title('Sample Mismatch Loss')
    plt.grid(True, which="both", ls="--", lw=0.5)
    plt.tight_layout()
    plt.savefig(f"{samples_dir}/mismatch_loss.png", dpi=300)
    plt.close()
    print(f"Plot saved to: {samples_dir}/mismatch_loss.png")
