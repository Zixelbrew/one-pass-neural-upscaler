"""Trainer: Charbonnier + LPIPS + temporal consistency, AMP, resumable."""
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
from model import Net, count_params
from dataset import build_loaders

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def warp_by_mv(img, mv):
    """img: (B,3,H,W); mv: (B,2,H,W) in full-res pixels.
    Convention (measured): sample(cur, x - mv) ~= prev, so this is the reprojection."""
    B, _, H, W = img.shape
    yy, xx = torch.meshgrid(
        torch.arange(H, device=img.device, dtype=img.dtype),
        torch.arange(W, device=img.device, dtype=img.dtype), indexing="ij")
    gx = (xx - mv[:, 0]) / W * 2 - 1
    gy = (yy - mv[:, 1]) / H * 2 - 1
    grid = torch.stack([gx, gy], dim=-1)
    return F.grid_sample(img, grid, mode="bilinear", padding_mode="zeros",
                         align_corners=False)


def charbonnier(a, b, eps=1e-3):
    return torch.sqrt((a - b) ** 2 + eps ** 2).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(REPO, "data", "train"))
    ap.add_argument("--out", default=os.path.join(REPO, "checkpoints"))
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--w-lpips", type=float, default=0.1)
    ap.add_argument("--w-temp", type=float, default=0.5)
    ap.add_argument("--w-xi", type=float, default=0.02)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--ckpt-every", type=int, default=500)
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument("--resume", default="")
    ap.add_argument("--init-from", default="", help="load weights only, start a fresh run")
    ap.add_argument("--val-clips", type=int, default=6)
    ap.add_argument("--no-xi", action="store_true", help="ablation: disable the shared latent")
    ap.add_argument("--clip-range", default="")
    ap.add_argument("--tag", default="run")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    log_path = os.path.join(REPO, "logs", f"train_{args.tag}.csv")
    new_log = not os.path.exists(log_path) or not args.resume
    logf = open(log_path, "a", newline="")
    logw = csv.writer(logf)
    if new_log:
        logw.writerow(["step", "loss", "l1", "lpips", "temporal", "xi_std", "lr", "sec"])

    tl, vl = build_loaders(args.data, crop=args.crop, batch=args.batch,
                           workers=args.workers, val_clips=args.val_clips,
                           clip_range=args.clip_range)
    print(f"train pairs={len(tl.dataset)} val pairs={len(vl.dataset)}")
    print(f"train clips={len(tl.dataset.clips)} val clips={len(vl.dataset.clips)}")

    dev = "cuda"
    torch.backends.cudnn.benchmark = True
    net = Net(use_xi=not args.no_xi).to(dev)
    print("params M:", count_params(net) / 1e6)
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
    if args.init_from and os.path.exists(args.init_from):
        ck = torch.load(args.init_from, map_location=dev)
        net.load_state_dict(ck["net"])
        print(f"initialised weights from {args.init_from} (step {ck.get('step')}), "
              f"fresh optimiser, step counter reset", flush=True)
    if args.resume and os.path.exists(args.resume):
        ck = torch.load(args.resume, map_location=dev)
        net.load_state_dict(ck["net"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        if "sched" in ck:
            sched.load_state_dict(ck["sched"])
        step = ck["step"]
        print("resumed from", args.resume, "step", step)

    def save(path, step):
        torch.save(dict(net=net.state_dict(), opt=opt.state_dict(),
                        scaler=scaler.state_dict(), sched=sched.state_dict(),
                        step=step), path)

    it = iter(tl)
    t0 = time.time()
    running = None
    while step < args.steps:
        try:
            b = next(it)
        except StopIteration:
            it = iter(tl)
            b = next(it)

        x = b["x"].to(dev, non_blocking=True)
        xp = b["x_prev"].to(dev, non_blocking=True)
        gt = b["gt"].to(dev, non_blocking=True)
        gtp = b["gt_prev"].to(dev, non_blocking=True)
        mv = b["mv"].to(dev, non_blocking=True)
        valid = b["valid"].to(dev, non_blocking=True)

        with torch.autocast("cuda", dtype=torch.float16):
            pred, xi = net(x)
        # previous frame is only a target for the temporal term: no grad needed
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            predp, xi_prev = net(xp)

        pred = pred.float()
        predp = predp.float()
        xi_prev = xi_prev.float() if xi_prev is not None else None

        l1 = charbonnier(pred, gt)
        # LPIPS is the most expensive term; run it every other step and
        # double its weight so the average contribution is unchanged.
        if step % 2 == 0:
            lp = lpips_fn(pred * 2 - 1, gt * 2 - 1).mean() * args.w_lpips * 2
        else:
            lp = torch.zeros((), device=dev)

        # temporal: reproject current prediction to previous frame
        pred_w = warp_by_mv(pred, mv)
        tdiff = (pred_w - predp).abs().mean(1, keepdim=True)
        v = valid
        temporal = (tdiff * v).sum() / (v.sum() + 1e-6)
        # static-region flicker: same pixels with ~zero motion must not change
        static = (mv.abs().sum(1, keepdim=True) < 1.0).float() * v
        flicker = ((pred - predp).abs().mean(1, keepdim=True) * static).sum() / (static.sum() + 1e-6)

        # xi consistency: the shared state must describe the scene, not the frame
        if xi is not None:
            xi_cons = ((xi - xi_prev.float()) ** 2).mean()
        else:
            xi_cons = torch.zeros((), device=dev)
        loss = (l1 + lp + args.w_temp * (temporal + 0.5 * flicker)
                + args.w_xi * xi_cons)

        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        step += 1

        vals = [float(l1), float(lp) / max(args.w_lpips * 2, 1e-6), float(temporal)]
        xi_std = float(xi.detach().std()) if xi is not None else 0.0
        running = vals if running is None else [0.98 * a + 0.02 * b2 for a, b2 in zip(running, vals)]

        if step % 50 == 0:
            dt = time.time() - t0
            print(f"step {step} loss {float(loss):.4f} l1 {running[0]:.4f} "
                  f"lpips {running[1]:.4f} temp {running[2]:.4f} "
                  f"xi_std {xi_std:.3f} lr {sched.get_last_lr()[0]:.2e} "
                  f"{step / dt:.2f} it/s", flush=True)
            logw.writerow([step, float(loss), running[0], running[1], running[2],
                           xi_std, sched.get_last_lr()[0], f"{dt:.1f}"])
            logf.flush()

        if step % args.ckpt_every == 0:
            save(os.path.join(args.out, f"{args.tag}_last.pt"), step)
            save(os.path.join(args.out, f"{args.tag}_s{step}.pt"), step)

        if step % args.val_every == 0 and len(vl) > 0:
            net.eval()
            ps, ts = [], []
            with torch.no_grad():
                for j, vb in enumerate(vl):
                    if j >= 48:
                        break
                    vx = vb["x"].to(dev)
                    vgt = vb["gt"].to(dev)
                    vmv = vb["mv"].to(dev)
                    vvv = vb["valid"].to(dev)
                    with torch.autocast("cuda", dtype=torch.float16):
                        vp, _ = net(vx)
                    vp = vp.float()
                    mse = ((vp - vgt) ** 2).mean().item()
                    ps.append(10 * math.log10(1.0 / max(mse, 1e-8)))
                    vpw = warp_by_mv(vp, vmv)
                    d = (vpw - vp).abs().mean(1, keepdim=True)
                    ts.append(float((d * vvv).sum() / (vvv.sum() + 1e-6)))
            net.train()
            print(f"  [val] step {step} psnr {np.mean(ps):.2f} temporal {np.mean(ts):.4f}", flush=True)

    save(os.path.join(args.out, f"{args.tag}_last.pt"), step)
    print("done", step, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
