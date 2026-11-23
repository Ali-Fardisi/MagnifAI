"""Write the EMA weights of a CFM training checkpoint ([model, optimizer, epoch, step, ema], from main.py) as a plain
state dict: the format of the released weights, used with main.py --sample --ckpt <file>.
Usage: python tools/extract_ema_weights.py exps/logs/<doc>/checkpoint_40000.pth magnifai_cfm_ema_iter40000.pt"""
import argparse

import torch

ap = argparse.ArgumentParser()
ap.add_argument("checkpoint")
ap.add_argument("out")
args = ap.parse_args()
states = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
assert len(states) == 5, "checkpoint has no EMA weights"
sd = {k.removeprefix("module."): v for k, v in states[0].items()}   # DataParallel runs prefix "module."
missing = set(states[4]) - set(sd)
assert not missing, f"EMA tensors without a model tensor: {sorted(missing)[:5]}"
sd.update(states[4])   # the EMA shadow covers every trainable parameter (EMAHelper.ema)
torch.save(sd, args.out)
print(f"step {states[3]}: {len(states[4])} EMA tensors of {len(sd)} -> {args.out}")
