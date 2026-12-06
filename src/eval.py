"""Evaluation: quality, temporal consistency, latency, VRAM.

Compares against a bicubic baseline (what you get for free).
"""
import os
import sys
import json
import time
import glob
import math
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import Net
from model_lr import NetLR
from dataset import build_frame_input, ClipCache, tonemap_np
from dataset_lr import build_frame_input_lr
from train import warp_by_mv

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def psnr(a, b):
    mse = ((a - b) ** 2).mean().item()
    return 10 * math.log10(1.0 / max(mse, 1e-10))


def ssim_simple(a, b, win=11):
    # a,b: (1,3,H,W); returns mean SSIM
    pad = win // 2
    mu_a = F.avg_pool2d(a, win, 1, pad)
    mu_b = F.avg_pool2d(b, win, 1, pad)
    va = F.avg_pool2d(a * a, win, 1, pad) - mu_a ** 2
    vb = F.avg_pool2d(b * b, win, 1, pad) - mu_b ** 2
    cab = F.avg_pool2d(a * b, win, 1, pad) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * mu_a * mu_b + c1) * (2 * cab + c2)) / \
        ((mu_a ** 2 + mu_b ** 2 + c1) * (va + vb + c2))
    return s.mean().item()


def temporal_metric(pred_seq, mv_seq, valid_seq):
    """Mean abs difference between warped current and previous prediction."""
    vals = []
    for t in range(1, len(pred_seq)):
        w = warp_by_mv(pred_seq[t][None].float(), mv_seq[t][None].float())
        d = (w - pred_seq[t - 1][None]).abs().mean(1, keepdim=True)
        v = valid_seq[t][None]
        vals.append(float((d * v).sum() / (v.sum() + 1e-6)))
    return float(np.mean(vals)) if vals else 0.0


def flicker_metric(pred_seq, mv_seq, valid_seq):
    """Changes in static regions (|mv| < 1px)."""
    vals = []
    for t in range(1, len(pred_seq)):
        static = ((mv_seq[t][None].float().abs().sum(1, keepdim=True) < 1.0).float()
                  * valid_seq[t][None].float())
        d = (pred_seq[t][None].float() - pred_seq[t - 1][None].float()).abs().mean(1, keepdim=True)
        vals.append(float((d * static).sum() / (static.sum() + 1e-6)))
    return float(np.mean(vals)) if vals else 0.0


def load_clip_frames(clip_dir):
    cache = ClipCache(1)
    return cache.get(clip_dir, clip_dir)


def to_pil(t):
    a = t.detach().float().clamp(0, 1).cpu().numpy().transpose(1, 2, 0)
    return Image.fromarray((a * 255 + 0.5).astype(np.uint8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--data", default=os.path.join(REPO, "data", "train"))
    ap.add_argument("--out", default=os.path.join(REPO, "samples", "eval"))
    ap.add_argument("--val-clips", type=int, default=6)
    ap.add_argument("--clip-range", default="", help="e.g. 0000:0060 to restrict by clip index")
    ap.add_argument("--max-frames", type=int, default=48)
    ap.add_argument("--latency", action="store_true")
    ap.add_argument("--arch", choices=["hr", "lr"], default="hr")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    dev = "cuda"
    ck = torch.load(args.ckpt, map_location=dev) if args.ckpt else None
    # infer whether the checkpoint has the shared latent
    use_xi = True
    if ck is not None:
        use_xi = any(k.startswith("xi_enc") for k in ck["net"])
    net = (NetLR(use_xi=use_xi) if args.arch == "lr" else Net(use_xi=use_xi)).to(dev).half().eval()
    if ck is not None:
        net.load_state_dict({k: v.half() for k, v in ck["net"].items()})
        print("loaded", args.ckpt, "step", ck.get("step"), "use_xi=", use_xi)

    clips = sorted(glob.glob(os.path.join(args.data, "clip*")))
    clips = [c for c in clips if os.path.exists(os.path.join(c, "done.txt"))]
    if args.clip_range:
        a, b = args.clip_range.split(":")
        clips = [c for c in clips
                 if a <= os.path.basename(c)[4:8] < b]
    clips = clips[-args.val_clips:] if args.val_clips > 0 else clips
    print("eval clips:", [os.path.basename(c) for c in clips])

    import lpips
    lpips_fn = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()

    res = {"model": [], "bicubic": []}
    for ci, cdir in enumerate(clips):
        frames = load_clip_frames(cdir)[:args.max_frames]
        pred_seq, bic_seq, mv_seq, val_seq = [], [], [], []
        for fr in frames:
            if args.arch == "lr":
                x, gt, mv, valid = build_frame_input_lr(fr)
                bic = F.interpolate(x[:3][None], scale_factor=2, mode="bicubic",
                                    align_corners=False)[0]
            else:
                x, gt, mv, valid = build_frame_input(fr)
                bic = x[:3]
            xd = x[None].to(dev).half()
            with torch.no_grad():
                pred, _ = net(xd)
            pred = pred.float()[0].cpu()
            bic = bic.float().cpu()
            pred_seq.append(pred)
            bic_seq.append(bic)
            mv_seq.append(mv)
            val_seq.append(valid)

        gt_seq = [torch.from_numpy(tonemap_np(fr["gt"])).permute(2, 0, 1).float()
                  for fr in frames]

        for name, seq in (("model", pred_seq), ("bicubic", bic_seq)):
            ps = [psnr(seq[i], gt_seq[i]) for i in range(len(seq))]
            ss = [ssim_simple(seq[i][None], gt_seq[i][None]) for i in range(min(len(seq), 12))]
            lp = []
            with torch.no_grad():
                for i in range(min(len(seq), 12)):
                    lp.append(float(lpips_fn(seq[i][None].to(dev) * 2 - 1,
                                             gt_seq[i][None].to(dev) * 2 - 1)))
            tc = temporal_metric(seq, mv_seq, val_seq)
            fl = flicker_metric(seq, mv_seq, val_seq)
            res[name].append(dict(clip=os.path.basename(cdir), psnr=float(np.mean(ps)),
                                  ssim=float(np.mean(ss)), lpips=float(np.mean(lp)),
                                  temporal=tc, flicker=fl))
            print(f"  {os.path.basename(cdir)} {name:8s} psnr {np.mean(ps):.2f} "
                  f"ssim {np.mean(ss):.3f} lpips {np.mean(lp):.4f} "
                  f"temp {tc:.4f} flicker {fl:.4f}", flush=True)

        if ci == 0:
            W = frames[0]["gt"].shape[1]
            gap = max(1, len(frames) // 4)
            rows = []
            for i in range(0, len(frames), gap):
                trio = np.concatenate([
                    np.array(to_pil(pred_seq[i])),
                    np.array(to_pil(bic_seq[i])),
                    np.array(to_pil(gt_seq[i].clamp(0, 1))),
                ], axis=1)
                rows.append(trio)
            Image.fromarray(np.concatenate(rows, axis=0)).save(
                os.path.join(args.out, "compare_strip.png"))

    summary = {}
    for name in res:
        summary[name] = {k: float(np.mean([r[k] for r in res[name]]))
                         for k in ("psnr", "ssim", "lpips", "temporal", "flicker")}
        print(f"\n{name.upper()}: " + " ".join(f"{k}={v:.4f}" for k, v in summary[name].items()))

    # ---- latency / VRAM
    lat = {}
    if args.latency:
        for (W, H) in [(640, 360), (1280, 720), (1920, 1080)]:
            hh, ww = (H // 2, W // 2) if args.arch == "lr" else (H, W)
            x = torch.rand(1, 15, hh, ww, device=dev).half()
            for _ in range(5):
                with torch.no_grad():
                    net(x)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            ts = []
            for _ in range(60):
                e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
                e0.record()
                with torch.no_grad():
                    net(x)
                e1.record()
                torch.cuda.synchronize()
                ts.append(e0.elapsed_time(e1))
            ts = np.array(ts)
            vram = torch.cuda.max_memory_allocated() / 1024 ** 2
            lat[f"{W}x{H}"] = dict(median_ms=float(np.median(ts)),
                                   p95_ms=float(np.percentile(ts, 95)),
                                   vram_mb=float(vram))
            print(f"latency {W}x{H}: median {np.median(ts):.2f} ms "
                  f"p95 {np.percentile(ts, 95):.2f} ms vram {vram:.0f} MB")

    summary["latency"] = lat
    with open(os.path.join(args.out, "metrics.json"), "w") as fh:
        json.dump(dict(summary=summary, per_clip=res), fh, indent=2)
    print("\nwrote", os.path.join(args.out, "metrics.json"))


if __name__ == "__main__":
    main()
