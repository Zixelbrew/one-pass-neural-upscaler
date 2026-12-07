"""Train the LR model with a temporal EMA on the shared latent.

Difference from train_lr.py: samples are T consecutive frames from one clip, so
the latent state walks forward inside a shot instead of jumping between scenes.
The state is detached each step (no gradient through time) and normalised, which
is what keeps it from exploding.

    xi_t = alpha * xi_{t-1} + (1 - alpha) * enc(x_t)

Usage:
  python src/train_ema.py --steps 25000 --seq-len 4 --batch 4 --tag lr_ema2
"""
import os
import sys
import time
import math
import argparse
import csv
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_lr import NetLR
from model import count_params
from dataset_seq import build_loaders_seq
from train import warp_by_mv, charbonnier

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def norm_x(xi):
    """Keep the state on a fixed scale, like LayerNorm without learnable parts."""
    return xi / (xi.norm(dim=-1, keepdim=True) / math.sqrt(xi.shape[-1]) + 1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(REPO, "data", "train"))
    ap.add_argument("--cache-dir", default=os.path.join(REPO, "data", "lr_cache"))
    ap.add_argument("--out", default=os.path.join(REPO, "checkpoints"))
    ap.add_argument("--init", default=os.path.join(REPO, "checkpoints", "lr_last.pt"))
    ap.add_argument("--steps", type=int, default=25000)
    ap.add_argument("--batch", type=int, default=4, help="sequences per step")
    ap.add_argument("--seq-len", type=int, default=4, help="frames per sequence")
    ap.add_argument("--crop", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--ema", type=float, default=0.85)
    ap.add_argument("--w-lpips", type=float, default=0.1)
    ap.add_argument("--w-temp", type=float, default=0.6)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--ckpt-every", type=int, default=500)
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument("--val-clips", type=int, default=6)
    ap.add_argument("--clip-range", default="")
    ap.add_argument("--tag", default="lr_ema2")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    tl, vl = build_loaders_seq(args.data, args.cache_dir, crop=args.crop,
                               batch=args.batch, workers=args.workers,
                               val_clips=args.val_clips, clip_range=args.clip_range,
                               seq_len=args.seq_len)
    print(f"train seqs={len(tl.dataset)} val seqs={len(vl.dataset)} "
          f"T={args.seq_len} batch={args.batch}", flush=True)

    dev = "cuda"
    torch.backends.cudnn.benchmark = True
    net = NetLR(use_xi=True).to(dev)
    if args.init and os.path.exists(args.init):
        ck = torch.load(args.init, map_location=dev)
        net.load_state_dict(ck["net"])
        print("init from", args.init, "step", ck.get("step"), flush=True)
    print("params M:", round(count_params(net) / 1e6, 3))

    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, betas=(0.9, 0.99),
                            weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps))))
    scaler = torch.amp.GradScaler("cuda")

    import lpips
    lpips_fn = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
    for p in lpips_fn.parameters():
        p.requires_grad_(False)

    step = 0

    def save(path, step):
        torch.save(dict(net=net.state_dict(), opt=opt.state_dict(),
                        scaler=scaler.state_dict(), sched=sched.state_dict(),
                        step=step, ema=args.ema), path)

    it = iter(tl)
    t0 = time.time()
    running = None
    while step < args.steps:
        try:
            b = next(it)
        except StopIteration:
            it = iter(tl)
            b = next(it)
        x = b["x"].to(dev)          # (B,T,C,H,W)
        gt = b["gt"].to(dev)
        mv = b["mv"].to(dev)
        valid = b["valid"].to(dev)
        B, T = x.shape[0], x.shape[1]

        xi_prev = None
        preds_prev = None
        losses, l1s, lps, temps = [], [], [], []
        for t in range(T):
            xt, gtt, mvt, vt = x[:, t], gt[:, t], mv[:, t], valid[:, t]
            with torch.autocast("cuda", dtype=torch.float16):
                enc = net.compute_xi(xt)
                if xi_prev is None:
                    xi_t = enc
                else:
                    xi_t = args.ema * xi_prev + (1.0 - args.ema) * enc
                xi_t = norm_x(xi_t.float()).to(x.dtype)
                pred, _ = net(xt, xi_t)
            pred = pred.float()

            l1 = charbonnier(pred, gtt)
            if t % 2 == 0:
                lp = lpips_fn(pred * 2 - 1, gtt * 2 - 1).mean() * args.w_lpips * 2
            else:
                lp = torch.zeros((), device=dev)

            if t > 0:
                pred_w = warp_by_mv(pred, mvt)
                prev_pred = preds_prev.detach()
                tdiff = (pred_w - prev_pred).abs().mean(1, keepdim=True)
                temporal = (tdiff * vt).sum() / (vt.sum() + 1e-6)
            else:
                temporal = torch.zeros((), device=dev)

            loss_t = l1 + lp + args.w_temp * temporal
            losses.append(loss_t)
            l1s.append(l1.detach())
            lps.append(lp.detach())
            temps.append(temporal.detach())
            preds_prev = pred
            xi_prev = xi_t.detach()   # no gradient through time

        loss = torch.stack(losses).mean()
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        step += 1

        vals = [float(torch.stack(l1s).mean()), float(torch.stack(lps).mean()),
                float(torch.stack(temps).mean())]
        running = vals if running is None else [0.98 * a + 0.02 * b2 for a, b2 in zip(running, vals)]

        if step % 50 == 0:
            dt = time.time() - t0
            print(f"step {step} loss {float(loss):.4f} l1 {running[0]:.4f} "
                  f"lpips {running[1]:.4f} temp {running[2]:.4f} "
                  f"xi {float(xi_t.std()):.3f} {step/dt:.2f} it/s", flush=True)

        if step % args.ckpt_every == 0:
            save(os.path.join(args.out, f"{args.tag}_last.pt"), step)
            save(os.path.join(args.out, f"{args.tag}_s{step}.pt"), step)

    save(os.path.join(args.out, f"{args.tag}_last.pt"), step)
    print("done", step, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
