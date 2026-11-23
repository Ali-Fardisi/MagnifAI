"""Deterministic U-Net baseline: the same backbone, data and preprocessing as MagnifAI, trained to predict HC directly
from HT with an L2 (default) or L1 loss.

Differences from the CFM training are only those that turn the velocity field into a direct regressor:
  * input  = concat(zeros_like(HC), HT)   (8 channels, as in the CFM U-Net; the noisy-image slot is all zeros)
  * time   = 0 for every sample           (the time embedding becomes a constant learned bias)
  * target = HC; loss = mean squared error (--loss l2) or mean absolute error (--loss l1)
Everything else follows the config (configs/magnifai.yml): U-Net, AdamW lr 1e-4, betas (0.9, 0.999), eps 1e-8, weight
decay 0, batch 100, EMA 0.999; data = <data_dir>/crop{40x,10x_128}.npy / 65535, training rows [0, n_train) only.

Paper protocol (no test data is used):
  1. stopping criterion: train on rows 0-22,999, validate on rows 23,000-23,999 every 500 iterations
       python baseline/train_unet.py --config magnifai.yml --data-dir D --iters 40000 --val 23000:24000 \
           --val-every 500 --patience 10000 --out-dir exps/baseline/unet_l2_val
     (best validation MSE at 4,000 iterations in the paper);
  2. final baseline: all 24,000 training pairs for that many iterations
       python baseline/train_unet.py --config magnifai.yml --data-dir D --iters 4000 --out-dir exps/baseline/unet_l2
     → exps/baseline/unet_l2/unet_l2_ema_iter4000.pt (EMA weights).

Restartable: full checkpoints (model, optimizer, EMA, step, data order, RNG states) every --snapshot iterations in
--ckpt-dir (default <out-dir>/checkpoints); the run resumes from checkpoint_latest.pth and writes <out-dir>/DONE_iter<k>.
--accum auto splits a batch into micro-batches after a CUDA out-of-memory error (same gradients up to summation order).
--probe N runs N iterations on random data and reports speed and peak GPU memory (nothing is saved).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from main import dict2namespace  # noqa: E402
from models.ema import EMAHelper  # noqa: E402
from models.unet import UNetModel  # noqa: E402

UINT16_SCALE = 65535.0


def load_config(path: str, device):
    """The YAML config as a namespace (UNetModel reads data.* and model.*), with the device attached."""
    path = path if os.path.exists(path) else os.path.join(ROOT, "configs", path)
    config = dict2namespace(yaml.safe_load(open(path)))
    config.device = device
    return config


def load_training_data(data_dir: str, n_train: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(HC, HT) training tensors, float32 (N,4,H,W) in [0,1], converted in chunks to limit peak memory."""
    out = []
    for name in ("crop400x.npy", "crop100x_128.npy"):
        src = np.load(os.path.join(data_dir, name), mmap_mode="r")
        t = torch.empty((n_train, src.shape[3], src.shape[1], src.shape[2]), dtype=torch.float32)
        for s in range(0, n_train, 2000):
            chunk = np.asarray(src[s:min(s + 2000, n_train)], dtype=np.float32) / UINT16_SCALE
            t[s:s + len(chunk)] = torch.from_numpy(chunk.transpose(0, 3, 1, 2))
        out.append(t)
    return out[0], out[1]


def file_md5(path: str) -> str:
    return hashlib.md5(open(path, "rb").read()).hexdigest()


def save_atomic(obj, path: str):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


LOSSES = {"l2": F.mse_loss, "l1": F.l1_loss}


def accumulate_gradients(model, opt, hc, ht, idx, accum, device, zeros, t_zero, loss_fn=F.mse_loss) -> float:
    """One optimizer batch as ``accum`` micro-batches; returns the batch-mean loss. Gradients are identical for any
    ``accum`` because the U-Net has no batch-dependent layers (GroupNorm), up to floating-point summation order."""
    opt.zero_grad(set_to_none=True)
    micro = len(idx) // accum
    loss_val = 0.0
    for k in range(accum):
        sub = idx[k * micro:(k + 1) * micro]
        x_hc = hc[sub].to(device, non_blocking=True)
        x_ht = ht[sub].to(device, non_blocking=True)
        pred = model(torch.cat((zeros[:len(sub)], x_ht), dim=1), t_zero[:len(sub)])
        loss = loss_fn(pred, x_hc) / accum
        loss.backward()
        loss_val += loss.item()
    return loss_val


@torch.no_grad()
def validate(model, ema, eval_model, val_hc, val_ht, device, batch: int = 10) -> tuple[float, float]:
    """(MSE, MAE) of the current EMA weights on the validation rows (clipped predictions, mean over all pixels)."""
    eval_model.load_state_dict(model.state_dict())
    ema.ema(eval_model)
    eval_model.eval()
    se, ae, n = 0.0, 0.0, 0
    for i in range(0, len(val_hc), batch):
        y, x = val_ht[i:i + batch].to(device), val_hc[i:i + batch].to(device)
        pred = eval_model(torch.cat((torch.zeros_like(y), y), dim=1), torch.zeros(len(y), device=device))
        se += F.mse_loss(pred.clamp(0.0, 1.0), x, reduction="sum").item()
        ae += F.l1_loss(pred.clamp(0.0, 1.0), x, reduction="sum").item()
        n += x.numel()
    return se / n, ae / n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="magnifai.yml", help="config file (path, or name inside configs/)")
    ap.add_argument("--data-dir", default=None, help="folder with crop400x.npy and crop100x_128.npy (else data.path)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--ckpt-dir", default=None, help="full checkpoints (default <out-dir>/checkpoints)")
    ap.add_argument("--iters", type=int, default=40000)
    ap.add_argument("--batch", type=int, default=100)
    ap.add_argument("--accum", default="auto",
                    help="gradient-accumulation steps (micro-batch = batch/accum), or 'auto': start at 1 and, on a "
                         "CUDA out-of-memory error, retry the same batch with the next divisor of --batch")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--snapshot", type=int, default=5000)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=123457)  # main.py default
    ap.add_argument("--probe", type=int, default=0, help="run this many iterations, report speed/memory, save nothing")
    ap.add_argument("--val", default=None, help="validation rows 'start:end' taken out of the training split")
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--patience", type=int, default=10000, help="early-stopping patience in iterations (0 = off)")
    ap.add_argument("--loss", choices=sorted(LOSSES), default="l2", help="training loss (default l2 = MSE)")
    args = ap.parse_args()
    ckpt_dir = args.ckpt_dir or os.path.join(args.out_dir, "checkpoints")
    loss_fn = LOSSES[args.loss]
    prefix = f"unet_{args.loss}"                      # weight-file prefix: unet_l2_* or unet_l1_*
    vmetric = "mse" if args.loss == "l2" else "mae"   # validation stopping metric = the training objective
    auto_accum = args.accum == "auto"
    divisors = [d for d in range(1, args.batch + 1) if args.batch % d == 0]
    accum = 1 if auto_accum else int(args.accum)
    assert args.batch % accum == 0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = load_config(args.config, device)
    data_dir = args.data_dir or getattr(config.data, "path", None)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = True  # as in the CFM run
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1e9 if device.type == "cuda" else 0.0
    print(f"device {device} ({gpu}, {gpu_mem:.0f} GB), batch {args.batch}, accum {args.accum}, loss {args.loss}",
          flush=True)

    C, S = config.data.channels, config.data.image_size
    if args.probe:  # random data: GPU memory and speed do not depend on the image content
        g = torch.Generator().manual_seed(0)
        hc, ht = (torch.rand(2 * args.batch, C, S, S, generator=g) for _ in range(2))
    else:
        assert data_dir, "pass --data-dir or set data.path in the config"
        t0 = time.time()
        hc, ht = load_training_data(data_dir, config.data.n_train)
        print(f"loaded training data {tuple(hc.shape)} in {time.time() - t0:.0f}s", flush=True)
    val_hc = val_ht = None
    if args.val:
        vs, ve = (int(v) for v in args.val.split(":"))
        assert 0 < vs < ve <= len(hc), "validation rows must lie inside the training split"
        val_hc, val_ht = hc[vs:ve], ht[vs:ve]
        if ve == len(hc):
            hc, ht = hc[:vs], ht[:vs]
        else:
            hc, ht = torch.cat((hc[:vs], hc[ve:])), torch.cat((ht[:vs], ht[ve:]))
        print(f"validation rows {vs}-{ve - 1}: {len(val_hc)} pairs; training on {len(hc)} pairs", flush=True)
    n = len(hc)

    model = UNetModel(config).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0, betas=(0.9, 0.999), eps=1e-8,
                            amsgrad=False)
    ema = EMAHelper(mu=args.ema)
    ema.register(model)
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}", flush=True)

    step, epoch, pos = 0, 0, 0
    hardware = []  # one entry per run segment: from which step, on which GPU, with which accumulation
    best_val, best_step = float("inf"), 0
    eval_model = UNetModel(config).to(device) if args.val else None
    perm_gen = torch.Generator().manual_seed(args.seed)
    perm = torch.randperm(n, generator=perm_gen)
    latest = os.path.join(ckpt_dir, "checkpoint_latest.pth")
    if not args.probe and os.path.exists(latest):
        st = torch.load(latest, map_location=device, weights_only=False)
        assert st["args"].get("loss", "l2") == args.loss, f"checkpoint was trained with loss {st['args'].get('loss', 'l2')}"
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["optimizer"])
        ema.load_state_dict(st["ema"])
        # RNG states and the data order must stay on the CPU (map_location=cuda moves every tensor to the GPU)
        step, epoch, pos, perm = st["step"], st["epoch"], st["pos"], st["perm"].cpu()
        perm_gen.set_state(st["perm_gen"].cpu())
        torch.set_rng_state(st["torch_rng"].cpu())
        if device.type == "cuda":
            torch.cuda.set_rng_state(st["cuda_rng"].cpu())
        hardware = st.get("hardware", [])
        best_val, best_step = st.get("val", {}).get("best_val", best_val), st.get("val", {}).get("best_step", 0)
        print(f"resumed from {latest} at step {step}", flush=True)
    hardware.append({"from_step": step, "gpu": gpu, "accum": accum})

    if not args.probe:
        os.makedirs(args.out_dir, exist_ok=True)
        os.makedirs(ckpt_dir, exist_ok=True)
        log_path = os.path.join(args.out_dir, "train_log.csv")
        if not os.path.exists(log_path):
            open(log_path, "w").write("step,epoch,loss_mean_since_last_log,seconds,accum\n")
        val_path = os.path.join(args.out_dir, "val_log.csv")
        if args.val and not os.path.exists(val_path):
            open(val_path, "w").write("step,val_mse,best_val_mse,best_step\n" if args.loss == "l2" else
                                      "step,val_mae,best_val_mae,best_step,val_mse\n")

    total = args.probe or args.iters
    zeros = torch.zeros((args.batch, C, S, S), device=device)
    t_zero = torch.zeros((args.batch,), device=device)
    running, n_run, t_log, t_probe = 0.0, 0, time.time(), None
    model.train()
    while step < total:
        if pos + args.batch > n:  # new epoch (24,000 / 100 divides exactly, as in the CFM DataLoader)
            epoch += 1
            pos = 0
            perm = torch.randperm(n, generator=perm_gen)
        idx = perm[pos:pos + args.batch]
        pos += args.batch
        while True:
            try:
                loss_val = accumulate_gradients(model, opt, hc, ht, idx, accum, device, zeros, t_zero, loss_fn)
                break
            except torch.cuda.OutOfMemoryError:
                larger = [d for d in divisors if d > accum]
                if not auto_accum or not larger:
                    raise
                opt.zero_grad(set_to_none=True)
                print(f"out of memory with micro-batch {args.batch // accum}; retrying the same batch with "
                      f"{larger[0]} x {args.batch // larger[0]}", flush=True)
                accum = larger[0]
                hardware[-1]["accum"] = accum
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
        opt.step()
        ema.update(model)
        step += 1
        running += loss_val
        n_run += 1

        if args.probe and step == 3:
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_probe = time.time()
        if not args.probe and step % args.log_every == 0:
            with open(log_path, "a") as fh:
                fh.write(f"{step},{epoch},{running / n_run:.6e},{time.time() - t_log:.1f},{accum}\n")
            print(f"step {step} epoch {epoch} loss {running / n_run:.5e} ({time.time() - t_log:.0f}s)", flush=True)
            running, n_run, t_log = 0.0, 0, time.time()
        stop = False
        if args.val and not args.probe and step % args.val_every == 0:
            v_mse, v_mae = validate(model, ema, eval_model, val_hc, val_ht, device)
            v = v_mse if vmetric == "mse" else v_mae
            if v < best_val:
                best_val, best_step = v, step
                save_atomic(eval_model.state_dict(), os.path.join(args.out_dir, f"{prefix}_ema_best.pt"))
            with open(val_path, "a") as fh:
                fh.write(f"{step},{v:.6e},{best_val:.6e},{best_step}\n" if args.loss == "l2" else
                         f"{step},{v:.6e},{best_val:.6e},{best_step},{v_mse:.6e}\n")
            print(f"step {step} validation {vmetric.upper()} {v:.5e} (best {best_val:.5e} at {best_step})", flush=True)
            stop = args.patience > 0 and step - best_step >= args.patience
            if stop:
                print(f"early stop: no improvement for {step - best_step} iterations", flush=True)
            model.train()
        if not args.probe and (step % args.snapshot == 0 or step == args.iters or stop):
            st = {"model": model.state_dict(), "optimizer": opt.state_dict(), "ema": ema.state_dict(),
                  "step": step, "epoch": epoch, "pos": pos, "perm": perm, "perm_gen": perm_gen.get_state(),
                  "torch_rng": torch.get_rng_state(),
                  "cuda_rng": torch.cuda.get_rng_state() if device.type == "cuda" else torch.zeros(1),
                  "args": vars(args), "hardware": hardware,
                  "val": {"best_val": best_val, "best_step": best_step}}
            save_atomic(st, os.path.join(ckpt_dir, f"checkpoint_{step}.pth"))
            save_atomic(st, latest)
            print(f"saved checkpoint at step {step}", flush=True)
        if stop:
            break

    if args.probe:
        if device.type == "cuda":
            torch.cuda.synchronize()
        sec = (time.time() - t_probe) / max(step - 3, 1)
        res = {"gpu": gpu, "gpu_mem_GB": round(gpu_mem, 1), "batch": args.batch, "accum": accum,
               "micro_batch": args.batch // accum, "sec_per_iter": round(sec, 3),
               "hours_for_40k": round(sec * 40000 / 3600, 1), "last_loss": loss_val,
               "peak_mem_GB": round(torch.cuda.max_memory_allocated() / 1e9, 1) if device.type == "cuda" else None}
        print("PROBE", json.dumps(res), flush=True)
        return

    # final EMA weights = the baseline model
    ema.ema(model)
    final = os.path.join(args.out_dir, f"{prefix}_ema_iter{step}.pt")  # = args.iters unless stopped early
    save_atomic(model.state_dict(), final)
    meta = {"loss": args.loss, "iters": args.iters, "batch": args.batch, "lr": args.lr, "ema": args.ema, "seed": args.seed,
            "hardware": hardware, "torch": torch.__version__, "cuda": torch.version.cuda,
            "python": platform.python_version(), "weights_md5": file_md5(final),
            "code_md5": {f: file_md5(os.path.join(ROOT, f))
                         for f in ("baseline/train_unet.py", "models/unet.py", "models/nn.py", "models/ema.py")},
            "finished": time.strftime("%F %T")}
    if args.val:
        meta["validation"] = {"rows": args.val, "best_step": best_step, f"best_val_{vmetric}": best_val,
                              "stopped_at": step, "val_every": args.val_every, "patience": args.patience}
    json.dump(meta, open(os.path.join(args.out_dir, f"train_meta_iter{args.iters}.json"), "w"), indent=2)
    open(os.path.join(args.out_dir, f"DONE_iter{args.iters}"), "w").write(meta["finished"] + "\n")
    print("done", json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
