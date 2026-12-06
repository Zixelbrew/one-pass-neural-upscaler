"""Does a single shared xi remove tile seams?

Runs one frame three ways:
  1. monolith      - whole frame through the net (the reference)
  2. tiles, own xi - each tile computes its own state (what we benchmarked before)
  3. tiles, shared - one xi from the full frame, handed to every tile

Compares each against the monolith (PSNR) and measures a seam metric: the mean
absolute gradient along tile borders, normalised by the interior gradient.
A seam-free result should have seam_ratio close to 1.0.
"""
import os
import sys
import argparse
import glob
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import Net
from dataset import build_frame_input, ClipCache

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def psnr(a, b):
    mse = ((a - b) ** 2).mean().item()
    return 10 * np.log10(1.0 / max(mse, 1e-10))


def seam_ratio(img):
    """Border gradient vs interior gradient. 1.0 = no visible seam."""
    gx = (img[..., 1:] - img[..., :-1]).abs().mean()
    return float(gx)


def run_tiles(net, x, tile=256, shared_xi=None):
    """x: (1,C,H,W). Returns stitched output and per-tile xi (if not shared)."""
    _, C, H, W = x.shape
    out = torch.zeros(1, 3, H, W, device=x.device, dtype=x.dtype)
    wsum = torch.zeros(1, 1, H, W, device=x.device, dtype=x.dtype)
    n_y = (H + tile - 1) // tile
    n_x = (W + tile - 1) // tile
    for iy in range(n_y):
        for ix in range(n_x):
            y0, x0 = iy * tile, ix * tile
            y1, x1 = min(y0 + tile, H), min(x0 + tile, W)
            # pad the tile to full size so the net sees the same shape
            th, tw = y1 - y0, x1 - x0
            patch = torch.zeros(1, C, tile, tile, device=x.device, dtype=x.dtype)
            patch[:, :, :th, :tw] = x[:, :, y0:y1, x0:x1]
            xi = shared_xi if shared_xi is not None else None
            with torch.autocast("cuda", dtype=torch.float16):
                p, _ = net(patch, xi)
            p = p.float()[:, :, :th, :tw]
            # cosine window to blend borders
            wy = torch.hann_window(th, device=x.device).clamp_min(1e-3)[None, None, :, None]
            wx = torch.hann_window(tw, device=x.device).clamp_min(1e-3)[None, None, None, :]
            w = wy * wx
            out[:, :, y0:y1, x0:x1] += p * w
            wsum[:, :, y0:y1, x0:x1] += w
    return out / wsum.clamp_min(1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(REPO, "checkpoints", "run2_last.pt"))
    ap.add_argument("--clip", default="")
    ap.add_argument("--tile", type=int, default=256)
    args = ap.parse_args()

    dev = "cuda"
    ck = torch.load(args.ckpt, map_location=dev)
    use_xi = any(k.startswith("xi_enc") for k in ck["net"])
    net = Net(use_xi=use_xi).to(dev).half().eval()
    net.load_state_dict({k: v.half() for k, v in ck["net"].items()})
    print("loaded", args.ckpt, "use_xi=", use_xi)

    clips = sorted(glob.glob(os.path.join(REPO, "data", "train", "clip*")))
    clips = [c for c in clips if os.path.exists(os.path.join(c, "done.txt"))]
    cdir = args.clip or clips[-1]
    frames = ClipCache(1).get(cdir, cdir)
    fr = frames[len(frames) // 2]
    x, gt, mv, valid = build_frame_input(fr)
    x = x[None].to(dev).half()

    with torch.no_grad():
        ref, xi_full = net(x)
    ref = ref.float()

    with torch.no_grad():
        own = run_tiles(net, x, args.tile, shared_xi=None).float()
    with torch.no_grad():
        shared = run_tiles(net, x, args.tile, shared_xi=xi_full).float()

    print(f"\nclip {os.path.basename(cdir)} tile={args.tile}")
    for name, img in (("tiles, own xi", own), ("tiles, shared xi", shared)):
        p = psnr(img, ref)
        print(f"  {name:18s} PSNR vs monolith {p:6.2f} dB   grad {seam_ratio(img):.6f}")
    print(f"  {'monolith':18s} {'':22s} grad {seam_ratio(ref):.6f}")


if __name__ == "__main__":
    main()
