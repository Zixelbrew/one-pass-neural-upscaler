"""Render a side-by-side comparison video: model | bicubic | ground truth."""
import os
import sys
import glob
import subprocess
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import Net
from dataset import build_frame_input, ClipCache, tonemap_np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def label(img, text, x, y):
    """Draw a dark pill with white text at (x, y) in pixel coords."""
    d = ImageDraw.Draw(img, "RGBA")
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 18)
    except Exception:
        font = ImageFont.load_default()
    bbox = d.textbbox((0, 0), text, font=font)
    w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad = 5
    d.rectangle([x, y, x + w + 2 * pad, y + h + 2 * pad], fill=(0, 0, 0, 170))
    d.text((x + pad, y + pad - bbox[1]), text, fill=(255, 255, 255, 255), font=font)
    return img


def to8(t):
    a = t.detach().float().clamp(0, 1).cpu().numpy().transpose(1, 2, 0)
    return (a * 255 + 0.5).astype(np.uint8)


def main():
    ckpt = sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO, "checkpoints", "run2_last.pt")
    clip = sys.argv[2] if len(sys.argv) > 2 else None
    out = sys.argv[3] if len(sys.argv) > 3 else os.path.join(REPO, "samples", "compare.mp4")

    dev = "cuda"
    net = Net().to(dev).half().eval()
    ck = torch.load(ckpt, map_location=dev)
    net.load_state_dict({k: v.half() for k, v in ck["net"].items()})
    print("loaded", ckpt, "step", ck.get("step"))

    if clip is None:
        clips = [c for c in sorted(glob.glob(os.path.join(REPO, "data", "train", "clip*")))
                 if os.path.exists(os.path.join(c, "done.txt"))]
        clip = clips[-1]
    print("clip:", os.path.basename(clip))

    frames = ClipCache(1).get(clip, clip)
    tmp = os.path.join(REPO, "samples", "_vid_tmp")
    os.makedirs(tmp, exist_ok=True)

    for i, fr in enumerate(frames):
        x, gt, mv, valid = build_frame_input(fr)
        with torch.no_grad():
            pred, _ = net(x[None].to(dev).half())
        pred = pred.float()[0].cpu()
        bic = x[:3]
        left, mid, right = to8(pred), to8(bic), to8(gt)
        panel = np.concatenate([left, mid, right], axis=1)
        im = Image.fromarray(panel)
        pw = left.shape[1]
        label(im, "model", 10, 10)
        label(im, "bicubic", pw + 10, 10)
        label(im, "ground truth", 2 * pw + 10, 10)
        label(im, "input: 320x180, 2 spp, jitter", 10, left.shape[0] - 34)
        im.save(os.path.join(tmp, f"f{i:04d}.png"))
    print("frames:", len(frames))

    cmd = ["ffmpeg", "-y", "-framerate", "24", "-i", os.path.join(tmp, "f%04d.png"),
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", out]
    r = subprocess.run(cmd, capture_output=True, text=True)
    print("ffmpeg rc:", r.returncode, r.stderr[-300:] if r.returncode else "")
    print("wrote", out, os.path.getsize(out) // 1024, "KB")

    # also a still contact sheet
    idx = [0, len(frames) // 3, 2 * len(frames) // 3, len(frames) - 1]
    rows = [np.array(Image.open(os.path.join(tmp, f"f{i:04d}.png"))) for i in idx]
    sheet = os.path.join(REPO, "samples", "compare_sheet.png")
    Image.fromarray(np.concatenate(rows, axis=0)).save(sheet)
    print("wrote", sheet)


if __name__ == "__main__":
    main()
