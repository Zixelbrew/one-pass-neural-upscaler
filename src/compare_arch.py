"""Side-by-side: bicubic / LR model / HR model / ground truth.

Renders one frame from a held-out clip through both architectures and stacks the
results, so the speed/quality trade-off is visible rather than only tabulated.
"""
import os
import sys
import argparse
import glob
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import Net
from model_lr import NetLR
from dataset import build_frame_input, tonemap_np, ClipCache
from dataset_lr import build_frame_input_lr

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(arch, ckpt, dev):
    ck = torch.load(ckpt, map_location=dev)
    use_xi = any(k.startswith("xi_enc") for k in ck["net"])
    net = (NetLR(use_xi=use_xi) if arch == "lr" else Net(use_xi=use_xi))
    net = net.to(dev).half().eval()
    net.load_state_dict({k: v.half() for k, v in ck["net"].items()})
    return net


def to_img(t):
    a = t.detach().float().clamp(0, 1).cpu().numpy().transpose(1, 2, 0)
    return Image.fromarray((a * 255 + 0.5).astype(np.uint8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lr-ckpt", default=os.path.join(REPO, "checkpoints", "lr_last.pt"))
    ap.add_argument("--hr-ckpt", default=os.path.join(REPO, "checkpoints", "ft3_last.pt"))
    ap.add_argument("--clip", default="")
    ap.add_argument("--frame", type=int, default=24)
    ap.add_argument("--out", default=os.path.join(REPO, "samples", "arch_compare.png"))
    ap.add_argument("--scale", type=int, default=2, help="upscale factor of the panel output")
    args = ap.parse_args()
    dev = "cuda"

    net_lr = load("lr", args.lr_ckpt, dev)
    net_hr = load("hr", args.hr_ckpt, dev)

    clips = sorted(glob.glob(os.path.join(REPO, "data", "train", "clip*")))
    clips = [c for c in clips if os.path.exists(os.path.join(c, "done.txt"))]
    cdir = args.clip or clips[-1]
    frames = ClipCache(1).get(cdir, cdir)
    fr = frames[min(args.frame, len(frames) - 1)]

    x_lr, _, _, _ = build_frame_input_lr(fr)
    with torch.no_grad():
        pred_lr, _ = net_lr(x_lr[None].to(dev).half())
    pred_lr = pred_lr.float()[0].cpu()
    bic = F.interpolate(x_lr[:3][None], scale_factor=2, mode="bicubic",
                        align_corners=False)[0]

    x_hr, _, _, _ = build_frame_input(fr)
    with torch.no_grad():
        pred_hr, _ = net_hr(x_hr[None].to(dev).half())
    pred_hr = pred_hr.float()[0].cpu()

    gt = torch.from_numpy(tonemap_np(fr["gt"])).permute(2, 0, 1).float()

    panels = [("bicubic", bic), ("LR net", pred_lr), ("HR net", pred_hr), ("ground truth", gt)]
    imgs = [to_img(t) for _, t in panels]
    s = args.scale
    imgs = [im.resize((im.width * s, im.height * s), Image.BICUBIC) for im in imgs]
    w, h = imgs[0].size
    canvas = Image.new("RGB", (w * 2, h * 2), "black")
    dr = ImageDraw.Draw(canvas)
    for i, (name, _) in enumerate(panels):
        px, py = (i % 2) * w, (i // 2) * h
        canvas.paste(imgs[i], (px, py))
        dr.rectangle([px + 4, py + 4, px + 12 + 7 * len(name), py + 22], fill="black")
        dr.text((px + 8, py + 7), name, fill="white")
    canvas.save(args.out)
    print("wrote", args.out, canvas.size)
    print("clip:", os.path.basename(cdir))


if __name__ == "__main__":
    main()
