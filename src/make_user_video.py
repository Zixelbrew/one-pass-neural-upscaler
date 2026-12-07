"""Render a comparison video for a user clip: bicubic / model / ground truth.

Reads the npz frames produced by tools/render_user_scene.py, runs the LR
upscaler, and writes an mp4 where each frame shows the three panels side by
side with labels.

Usage:
  python src/make_user_video.py --clip data/user/clip_fixed --ckpt checkpoints/lr_last.pt \
      --out samples/user_compare.mp4
"""
import os
import sys
import glob
import json
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_lr import NetLR
from dataset_lr import build_frame_input_lr
from dataset import tonemap_np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_net(ckpt, dev):
    ck = torch.load(ckpt, map_location=dev)
    use_xi = any(k.startswith("xi_enc") for k in ck["net"])
    net = NetLR(use_xi=use_xi).to(dev).half().eval()
    net.load_state_dict({k: v.half() for k, v in ck["net"].items()})
    return net


def to_img(t, scale=1):
    a = t.detach().float().clamp(0, 1).cpu().numpy().transpose(1, 2, 0)
    im = Image.fromarray((a * 255 + 0.5).astype(np.uint8))
    if scale != 1:
        im = im.resize((im.width * scale, im.height * scale), Image.LANCZOS)
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", required=True)
    ap.add_argument("--ckpt", default=os.path.join(REPO, "checkpoints", "lr_last.pt"))
    ap.add_argument("--out", default=os.path.join(REPO, "samples", "user_compare.mp4"))
    ap.add_argument("--fps", type=int, default=4, help="slow playback so the eye can see")
    ap.add_argument("--max-width", type=int, default=640, help="per panel, for a small file")
    args = ap.parse_args()
    dev = "cuda"
    net = load_net(args.ckpt, dev)

    gbuf = sorted(glob.glob(os.path.join(args.clip, "f*_gbuf.npz")))
    lrf = {os.path.basename(p).split("_")[0]: p
           for p in glob.glob(os.path.join(args.clip, "f*_lr.npz"))}
    if not gbuf:
        raise SystemExit("no frames in " + args.clip)

    frames = []
    for gp in gbuf:
        fid = os.path.basename(gp).split("_")[0]
        g = np.load(gp)
        l = np.load(lrf[fid])
        fr = dict(gt=g["gt"].astype(np.float32), depth=g["depth"].astype(np.float32),
                  normal=g["normal"].astype(np.float32), albedo=g["albedo"].astype(np.float32),
                  mv=g["mv"].astype(np.float32), cam_mat=g["cam_mat"].astype(np.float32),
                  lr=l["lr"].astype(np.float32), jitter=l["jitter"].astype(np.float32))
        x, gt, mv, valid = build_frame_input_lr(fr)
        with torch.no_grad():
            pred, _ = net(x[None].to(dev).half())
        pred = pred.float()[0].cpu()
        bic = F.interpolate(x[:3][None], scale_factor=2, mode="bicubic",
                            align_corners=False)[0]
        gtimg = torch.from_numpy(tonemap_np(fr["gt"])).permute(2, 0, 1).float()

        pw = None
        imgs = []
        for t in (pred, bic, gtimg):
            im = to_img(t)
            if pw is None:
                pw = args.max_width
                im = im.resize((pw, int(pw * im.height / im.width)), Image.LANCZOS)
            else:
                im = im.resize((pw, imgs[0].height), Image.LANCZOS)
            imgs.append(im)
        w, h = imgs[0].size
        canvas = Image.new("RGB", (w * 3, h + 26), "black")
        d = ImageDraw.Draw(canvas)
        for i, (im, name) in enumerate(zip(imgs, ("model", "bicubic", "truth"))):
            canvas.paste(im, (i * w, 26))
            d.text((i * w + 8, 8), name, fill="white")
        frames.append(canvas)
        print("frame", fid, canvas.size)

    import imageio.v2 as imageio
    imageio.mimsave(args.out, [np.array(f) for f in frames], fps=args.fps,
                    quality=8, macro_block_size=1)
    print("wrote", args.out, round(os.path.getsize(args.out) / 1024**2, 1), "MB")


if __name__ == "__main__":
    main()
