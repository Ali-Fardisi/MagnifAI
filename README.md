# MagnifAI

Code for *Probabilistic inference of high-magnification single-cell images for liquid biopsy microscopy with
generative conditional flow matching* (Fardisi et al., submitted to Cell Reports Methods).

MagnifAI learns the conditional distribution p(HC | HT) of high-magnification, human-customized (HC, 400×) images
of single cells given the high-throughput (HT, 100×) whole-slide scan of the same cell. Images have four
immunofluorescence channels: DAPI, pan-cytokeratin (CK), CD45/CD31 and vimentin (VIM). The model is a conditional
flow-matching (CFM) model: a U-Net velocity field b(x_t, t | y) transports Gaussian noise to HC images, conditioned
on the HT image y. For each HT image we draw 100 samples and summarize them by their medoid (the prediction), the
pixel-wise mean, and the medoid-centered RMSD (an uncertainty map).

The repository also contains the deterministic U-Net baseline of the paper (same network, data and preprocessing,
trained to predict HC directly).

## Contents

```
main.py                   train the CFM model / draw samples
configs/magnifai.yml      paper configuration (smoke_test.yml: tiny test configuration)
runners/si_runner.py      training and sampling loops
models/                   U-Net (unet.py, nn.py, fp16_util.py), EMA, ODE samplers (__init__.py)
losses/                   flow-matching loss, optimizer
datasets/                 data loader and the fixed train/test split
baseline/                 deterministic U-Net baseline: train_unet.py, predict_unet.py
analysis/                 sample statistics and evaluation metrics: sample_stats.py, evaluate.py (metrics.py, fid.py)
tools/extract_ema_weights.py   EMA weights of a training checkpoint as a plain state dict (release format)
scripts/                  run scripts: train_cfm.sh, sample_cfm.sh, train_baseline.sh, evaluate.sh
tests/                    smoke test on synthetic data
```

## Installation

```bash
conda env create -f environment.yml      # Python 3.12, PyTorch 2.4.1, CUDA 11.8 (the versions used for the paper)
conda activate magnifai
```

For a CPU-only installation (enough for the smoke test), replace `pytorch-cuda=11.8` with `cpuonly` in
`environment.yml`. Training and sampling at full size need a GPU.

## Data

The model reads one folder with two arrays (uint16, shape `(N, 128, 128, 4)`, channel order DAPI, CK, CD45/CD31,
VIM):

| File | Content |
|---|---|
| `crop400x.npy` | HC crops, 128 × 128 pixels (the target) |
| `crop100x_128.npy` | HT crops of the same cells, 37 × 37 pixels bilinearly upsampled to 128 × 128 (the condition) |

Intensities are divided by 65535; no other normalization is applied. The split is fixed by row index: rows
0–23,999 are the training set and rows 24,000–24,999 the test set (`data.n_train`, `data.n_test` in the config).
The split is by image pair, not by patient.

The images are de-identified patient data and are not part of this repository. They are available from the
BloodPAC Data Commons (BloodPAC Portal Dataset ID BPPDS-0000009), together with `test_ids_659.txt`, the list of the
659 test images analyzed in the paper (see Evaluation).

## Pretrained weights

The weights are released on Zenodo, together with an archived copy of this code (release v1.0.0):
[doi:10.5281/zenodo.24796031](https://doi.org/10.5281/zenodo.24796031). They are not in this repository.

| File | Model |
|---|---|
| `magnifai_cfm_ema_iter40000.pt` | MagnifAI velocity network, EMA weights at 40,000 iterations (the paper model) |
| `unet_l2_ema_iter4000.pt` | deterministic U-Net baseline, EMA weights at 4,000 iterations |

## Training MagnifAI

```bash
bash scripts/train_cfm.sh /path/to/data
# same as: python main.py --config magnifai.yml --data_dir /path/to/data --doc magnifai --ni
```

All scripts in `scripts/` are run from the repository root with the environment active. Checkpoints are written to `exps/logs/magnifai/checkpoint_<step>.pth` every 5,000 iterations; training stops at
40,000 iterations (`training.n_iters`). Settings: batch 100, AdamW (lr 1e-4, no weight decay), EMA 0.999, seed 123457.
40,000 iterations took about 14 h on one A100 (80 GB), including the snapshot sampling at every checkpoint.
`--resume_training` continues from the last checkpoint; the script adds it when a checkpoint exists.

Every 100 iterations the flow-matching loss of the EMA model is also logged on one batch of the test split
(`test_loss`). In the paper this loss was used to choose the 40,000-iteration checkpoint, as stated in the Methods.

## Sampling

```bash
# from the released weights
bash scripts/sample_cfm.sh /path/to/data /path/to/magnifai_cfm_ema_iter40000.pt
# same as: python main.py --sample --config magnifai.yml --data_dir /path/to/data --doc magnifai --ni \
#              -i samples_iter40000 --ckpt /path/to/magnifai_cfm_ema_iter40000.pt
# from your own training run (exps/logs/magnifai/checkpoint_40000.pth)
bash scripts/sample_cfm.sh /path/to/data
```

For every test image k (1-based), `exps/image_samples/samples_iter40000/samples_condition<k>_chpt40000.pth` holds
the 100 samples as a float32 tensor `(100, 4, 128, 128)` (unclipped), together with a PNG preview. Samples are drawn
by integrating dx/dt = b(x, t | y) from t = 0 to 1 with SciPy's adaptive RK45 (atol 1e-6, rtol 1e-3). This takes
about 1 min per test image on one A100. To split the 1,000 test images over several GPUs, give each run a range of
test images (0-based, end excluded), e.g. `START=0 END=500 bash scripts/sample_cfm.sh ...` and
`START=500 END=1000 bash scripts/sample_cfm.sh ...` (`main.py --start 0 --end 500`). All runs write into the same
folder. The paper's sample set was produced in three such runs (test images 1–200, 201–600, 601–1,000), each starting
from seed 123457.

## Deterministic U-Net baseline

Same U-Net, data and optimizer settings; input concat(zeros, HT), time fixed at 0, target HC, MSE loss. The number
of iterations was chosen on a validation split taken from the training set (no test data):

```bash
bash scripts/train_baseline.sh /path/to/data      # runs the three steps below
```

```bash
# 1. stopping criterion: train on rows 0-22,999, validate on rows 23,000-23,999 every 500 iterations
python baseline/train_unet.py --config magnifai.yml --data-dir /path/to/data --iters 40000 \
    --val 23000:24000 --val-every 500 --patience 10000 --out-dir exps/baseline/unet_l2_val
# 2. final model: all 24,000 training pairs for the best number of iterations (4,000 in the paper)
python baseline/train_unet.py --config magnifai.yml --data-dir /path/to/data --iters 4000 --out-dir exps/baseline/unet_l2
# 3. predictions for the 1,000 test images (unclipped float32, (1000, 128, 128, 4))
python baseline/predict_unet.py --config magnifai.yml --data-dir /path/to/data \
    --weights exps/baseline/unet_l2/unet_l2_ema_iter4000.pt --out exps/baseline/unet_l2/pred_test.npy
```

`--loss l1` trains the same model with an L1 loss.

## Evaluation

```bash
bash scripts/evaluate.sh /path/to/data exps/image_samples/samples_iter40000 exps/baseline/unet_l2/pred_test.npy
# runs the two steps below
```

```bash
# 1. statistics of the 100 samples per test image: medoid, mean, MC-RMSD, coverage, uncertainty-error correlation
python analysis/sample_stats.py --data-dir /path/to/data --samples-dir exps/image_samples/samples_iter40000 \
    --out results/sample_stats [--test-ids ids.txt]
# 2. metrics of HT, MagnifAI (medoid), the sample mean and the baseline against HC, and FID (GPU recommended)
python analysis/evaluate.py --data-dir /path/to/data --stats results/sample_stats/sample_stats.h5 \
    --samples-dir exps/image_samples/samples_iter40000 --baseline exps/baseline/unet_l2/pred_test.npy --out results/evaluation
```

`--test-ids` is a text file of 0-based test rows (one per line) to evaluate; by default all 1,000 test images are
used. The paper reports the 659 test images kept after a manual quality check of the HC images; they are listed
in `test_ids_659.txt`, which comes with the dataset
(`IDS=/path/to/data/test_ids_659.txt bash scripts/evaluate.sh ...`).

| Output | Content |
|---|---|
| `results/sample_stats/summary.json` | coverage of the central 95 % interval (pooled over all pixel values; overall and per channel); Pearson r between the MC-RMSD map and the absolute-error map (mean ± SD over images) |
| `results/evaluation/summary.csv` | per method: MSE, SSIM, PSNR (mean ± SD over images), HFER (geometric mean), FID marginal and joint |
| `per_image.csv` (both folders) | the same quantities per test image |

Definitions (`analysis/metrics.py`):
- **Deterministic metrics.** MSE and PSNR are computed on the 4-channel image. SSIM is computed per channel and
  averaged, using scikit-image defaults. The data range is the max − min of the HC image. Predictions are clipped to
  [0, 1].
- **HFER (sharpness).** The fraction of spectral power above the HT Nyquist frequency, relative to the same fraction
  in the HC image.
- **Medoid.** The sample with the smallest sum of squared distances to all samples.
- **MC-RMSD.** The RMS deviation of the samples from the medoid, per pixel and channel.
- **FID.** Inception-V3 features of the RGB composites (red = CK + VIM, green = CD45/CD31 + VIM, blue = DAPI + VIM).
  - Marginal FID compares HC with each method. For MagnifAI, `summary.csv` gives the medoid's value; the paper
    reports the value for one random sample per HT image (`fid.json`, marginal `"sample"`).
  - Joint FID compares the pairs [HT | HC] with [HT | method]. For MagnifAI it uses one random non-medoid sample per
    HT image.

## Smoke test

```bash
bash tests/smoke_test.sh
```

This runs on tiny synthetic data on the CPU in a few minutes. It covers CFM training with snapshot sampling, sampling
from a checkpoint and from extracted EMA weights (the two must agree), baseline training (validation mode and final),
baseline predictions, the analysis scripts (without FID), and a forward pass of the full-size paper U-Net (89.7 M
parameters).

## Citation

See `CITATION.cff`. Please cite the article (reference to be updated on publication). The code and weights can be
cited with their Zenodo DOI, [10.5281/zenodo.24796031](https://doi.org/10.5281/zenodo.24796031).

## License and acknowledgments

MIT License (see `LICENSE`). The U-Net is adapted from OpenAI's
[improved-diffusion](https://github.com/openai/improved-diffusion), and the command-line structure, EMA helper and
optimizer setup from [DDIM](https://github.com/ermongroup/ddim). Both are MIT-licensed; see `THIRD_PARTY_NOTICES.md`.
