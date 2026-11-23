import os

import numpy as np
import torch
from torch.utils.data import Dataset


class MagnifAI128(Dataset):
    """Paired 128 x 128 crops, rows [n_start, n_end) of the dataset folder:
    crop400x.npy     HC images (the target x), uint16, shape (N, 128, 128, 4), channels DAPI, CK, CD45/CD31, VIM;
    crop100x_128.npy HT images (the condition y), same shape: 37 x 37 HT crops bilinearly upsampled to 128 x 128.
    Items are float32 tensors (4, 128, 128) divided by 65535 (no other normalization), returned as (x, y)."""

    def __init__(self, folder, n_start, n_end):
        self.dataset_x = self._load(os.path.join(folder, 'crop400x.npy'), n_start, n_end)
        self.dataset_y = self._load(os.path.join(folder, 'crop100x_128.npy'), n_start, n_end)

    @staticmethod
    def _load(path, n_start, n_end, chunk=2000):
        src = np.load(path, mmap_mode='r')
        assert n_end <= len(src), f"{path} has {len(src)} rows, need {n_end}"
        out = torch.empty((n_end - n_start, src.shape[3], src.shape[1], src.shape[2]), dtype=torch.float32)
        for s in range(n_start, n_end, chunk):   # chunked conversion keeps the peak memory low
            e = min(s + chunk, n_end)
            out[s - n_start:e - n_start] = torch.from_numpy(np.ascontiguousarray(src[s:e].transpose(0, 3, 1, 2))).float() / 65535.0
        return out

    def __len__(self):
        return len(self.dataset_x)

    def __getitem__(self, idx):
        return self.dataset_x[idx], self.dataset_y[idx]
