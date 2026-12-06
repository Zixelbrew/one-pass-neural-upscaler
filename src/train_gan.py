"""Adversarial fine-tune of the LR generator.

Generator : NetLR, initialised from the supervised checkpoint (lr_last.pt)
Discrim.  : PatchGAN (discriminator.py), 70x70 patches
Losses    : Charbonnier + LPIPS + temporal + flicker + lambda * hinge_G

The supervised loss keeps the frame close to the target; the adversarial term
adds crispness that L1 alone smooths away. Temporal and flicker terms stay
active so the generator cannot "boil" between frames.

Usage:
  python src/train_gan.py --init checkpoints/lr_last.pt --steps 15000 --tag gan
  python src/train_gan.py --init checkpoints/lr_last.pt --steps 15000 --tag gan_noxi --no-xi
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
from discriminator import PatchDisc, hinge_d, hinge_g
from dataset_lr import build_loaders_cached
from train import warp_by_mv, charbonnier

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(REPO, "data", "train"))
    ap.add_argument("--cache-dir", default=os.path.join(REPO, "data", "lr_cache"))
    ap.add_argument("--out", default=os.path.join(REPO, "checkpoints"))
    ap.add_argument("--init", default=os.path.join(REPO, "checkpoints", "lr_last.pt"))
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--crop", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--lr-d", type=float, default=1e-4)
    ap.add_argument("--w-lpips", type=float, default=0.1)
    ap.add_argument("--w-temp", type=float, default=0.5)
    ap.add_argument("--w-xi", type=float, default=0.02)
    ap.add_argument("--w-adv", type=float, default=0.1)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--ckpt-every", type=int, default=500)
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument("--val-clips", type=int, default=6)
    ap.add_argument("--clip-range", default="")
    ap.add_argument("--no-xi", action="store_true")
    ap.add_argument("--resume", default="")
    ap.add_argument("--tag", default="gan")
    ap.add_argument("--r1", type=float, default=10.0, help="R1 gradient penalty weight (0 disables)")
    ap.add_argument("--r1-every", type=int, default=16, help="apply R1 every N steps (lazy regularisation)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    log_path = os.path.join(REPO, "logs", f"train_{args.tag}.csv")
    logf = open(log_path, "a", newline="")
    logw = csv.writer(logf)
    if not os.path.exists(log_path) or os.path.getsize(log_path) == 0:
        logw.writerow(["step", "loss_g", "loss_d", "l1", "lpips", "temporal",
                       "flicker", "adv", "xi_std", "lr"])

    tl, vl = build_loaders_cached(args.data, args.cache_dir, crop=args.crop,
                                  batch=args.batch, workers=args.workers,
                                  val_clips=args.val_clips,
                                  clip_range=args.clip_range)
    print(f"train pairs={len(tl.dataset)} val pairs={len(vl.dataset)}", flush=True)

    dev = "cuda"
    torch.backends.cudnn.benchmark = True
    net = NetLR(use_xi=not args.no_xi).to(dev)
    if args.init and os.path.exists(args.init):
        ck = torch.load(args.init, map_location=dev)
        net.load_state_dict(ck["net"])
        print(f"generator initialised from {args.init} (step {ck.get('step')})", flush=True)
    print("G params M:", round(count_params(net) / 1e6, 3))

    disc = PatchDisc(cin=3).to(dev)
    print("D params M:", round(count_params(disc) / 1e6, 3))

    opt_g = torch.optim.AdamW(net.parameters(), lr=args.lr, betas=(0.5, 0.999),
                              weight_decay=0.0)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr_d, betas=(0.5, 0.999),
                              weight_decay=0.0)
    sched_g = torch.optim.lr_scheduler.LambdaLR(
        opt_g, lambda s: 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps))))
    sched_d = torch.optim.lr_scheduler.LambdaLR(
        opt_d, lambda s: 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps))))
    scaler_g = torch.amp.GradScaler("cuda")
    scaler_d = torch.amp.GradScaler("cuda")

    import lpips
    lpips_fn = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
    for p in lpips_fn.parameters():
        p.requires_grad_(False)

    step = 0
    if args.resume and os.path.exists(args.resume):
        ck = torch.load(args.resume, map_location=dev)
        net.load_state_dict(ck["net"])
        disc.load_state_dict(ck["disc"])
        opt_g.load_state_dict(ck["opt_g"])
        opt_d.load_state_dict(ck["opt_d"])
        scaler_g.load_state_dict(ck["scaler_g"])
        scaler_d.load_state_dict(ck["scaler_d"])
        step = ck["step"]
        print("resumed from", args.resume, "step", step, flush=True)

    def save(path, step):
        torch.save(dict(net=net.state_dict(), disc=disc.state_dict(),
                        opt_g=opt_g.state_dict(), opt_d=opt_d.state_dict(),
                        scaler_g=scaler_g.state_dict(), scaler_d=scaler_d.state_dict(),
                        sched_g=sched_g.state_dict(), sched_d=sched_d.state_dict(),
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
        mv = b["mv"].to(dev, non_blocking=True)
        valid = b["valid"].to(dev, non_blocking=True)

        # ---- discriminator step (fake detached)
        with torch.no_grad():
            with torch.autocast("cuda", dtype=torch.float16):
                fake_det, _ = net(x)
            fake_det = fake_det.float()
        real_in = (gt * 2 - 1).requires_grad_(args.r1 > 0)
        fake_in = fake_det * 2 - 1
        d_real = disc(real_in)
        d_fake = disc(fake_in)
        loss_d = hinge_d(d_real, d_fake)
        if args.r1 > 0 and step % args.r1_every == 0:
            # R1: penalise the gradient of D on real data. Without it a strong
            # D collapses and the generator starts chasing artefacts.
            g = torch.autograd.grad(outputs=d_real.sum(), inputs=real_in,
                                    create_graph=True)[0]
            loss_d = loss_d + args.r1 * 0.5 * g.pow(2).mean()
        opt_d.zero_grad(set_to_none=True)
        scaler_d.scale(loss_d).backward()
        scaler_d.step(opt_d)
        scaler_d.update()
        sched_d.step()

        # ---- generator step
        with torch.autocast("cuda", dtype=torch.float16):
            pred, xi = net(x)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            predp, xi_prev = net(xp)
        pred = pred.float()
        predp = predp.float()

        l1 = charbonnier(pred, gt)
        if step % 2 == 0:
            lp = lpips_fn(pred * 2 - 1, gt * 2 - 1).mean() * args.w_lpips * 2
        else:
            lp = torch.zeros((), device=dev)

        pred_w = warp_by_mv(pred, mv)
        tdiff = (pred_w - predp).abs().mean(1, keepdim=True)
        temporal = (tdiff * valid).sum() / (valid.sum() + 1e-6)
        static = (mv.abs().sum(1, keepdim=True) < 1.0).float() * valid
        flicker = ((pred - predp).abs().mean(1, keepdim=True) * static).sum() / (static.sum() + 1e-6)

        adv = hinge_g(disc(pred * 2 - 1)) * args.w_adv
        if xi is not None:
            xi_cons = ((xi - xi_prev.float()) ** 2).mean()
        else:
            xi_cons = torch.zeros((), device=dev)

        loss_g = (l1 + lp + args.w_temp * (temporal + 0.5 * flicker)
                  + adv + args.w_xi * xi_cons)

        opt_g.zero_grad(set_to_none=True)
        scaler_g.scale(loss_g).backward()
        scaler_g.unscale_(opt_g)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        scaler_g.step(opt_g)
        scaler_g.update()
        sched_g.step()
        step += 1

        vals = [float(l1), float(lp) / max(args.w_lpips * 2, 1e-6),
                float(temporal), float(flicker), float(adv), float(loss_d)]
        xi_std = float(xi.detach().std()) if xi is not None else 0.0
        running = vals if running is None else [0.98 * a + 0.02 * b2 for a, b2 in zip(running, vals)]

        if step % 50 == 0:
            dt = time.time() - t0
            print(f"step {step} G {float(loss_g):.4f} D {running[5]:.3f} "
                  f"l1 {running[0]:.4f} lpips {running[1]:.4f} temp {running[2]:.4f} "
                  f"flick {running[3]:.4f} adv {running[4]:.4f} xi {xi_std:.3f} "
                  f"{step/dt:.2f} it/s", flush=True)
            logw.writerow([step, float(loss_g), running[5], running[0], running[1],
                           running[2], running[3], running[4], xi_std,
                           sched_g.get_last_lr()[0]])
            logf.flush()

        if step % args.ckpt_every == 0:
            save(os.path.join(args.out, f"{args.tag}_last.pt"), step)
            save(os.path.join(args.out, f"{args.tag}_s{step}.pt"), step)

        if step % args.val_every == 0 and len(vl) > 0:
            net.eval()
            ps, ts, fl = [], [], []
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
