"""Upscale one EXR frame with the LR model.

Called by the Blender add-on: reads a multilayer EXR, builds the 15-channel
conditioning exactly like the training pipeline, runs the network, writes PNG.
"""
import os
import sys
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("NEURAL_UPSCALE_REPO") or os.path.dirname(HERE)
CONTENT_DIR = os.environ.get("NEURAL_UPSCALE_CONTENT") or os.path.join(REPO, "src")
sys.path.insert(0, CONTENT_DIR)

from model_lr import NetLR  # noqa: E402


def read_exr(path):
    import OpenEXR
    f = OpenEXR.File(path)
    out = {}
    for part in f.parts:
        names = list(part.channels.keys())
        if names == ["Image"]:
            out["image"] = np.array(part.channels["Image"].pixels).astype(np.float32)
        elif names and names[0].startswith("Depth"):
            out["depth"] = np.array(part.channels[names[0]].pixels).astype(np.float32)
        elif names and names[0].startswith("Normal"):
            out["normal"] = np.stack([np.array(part.channels[f"Normal.{c}"].pixels).astype(np.float32)
                                      for c in "XYZ"], axis=-1)
        elif names and names[0].startswith("Diffuse"):
            out["albedo"] = np.array(part.channels[names[0]].pixels).astype(np.float32)
    return out


def tonemap(x):
    return (1.0 - np.exp(-np.maximum(x, 0.0))).astype(np.float32)


def depth_to_norm(d, near=0.1, far=100.0):
    d = np.where(d > 1e5, 0.0, d).astype(np.float32)
    valid = (d > 0).astype(np.float32)
    d = np.clip(d, near, far)
    n = 1.0 - (np.log(d) - np.log(near)) / (np.log(far) - np.log(near))
    return np.clip(n, 0, 1) * valid, valid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exr", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--scale", type=int, default=2)
    ap.add_argument("--out-w", type=int, default=0,
                    help="resize the result to this width (0 = keep)")
    ap.add_argument("--out-h", type=int, default=0)
    args = ap.parse_args()

    d = read_exr(args.exr)
    img = tonemap(d["image"][..., :3])
    h, w = img.shape[:2]
    gt_like = img

    depth, valid = depth_to_norm(d.get("depth", np.zeros((h, w), np.float32)))
    normal = d.get("normal", np.zeros((h, w, 3), np.float32))
    albedo = np.clip(d.get("albedo", np.zeros((h, w, 3), np.float32))[..., :3], 0, 1)

    # the EXR is already the low-resolution render: feed it as-is
    lw, lh = w, h

    def half(a):
        t = torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1)[None]
        return F.interpolate(t, size=(lh, lw), mode="area")[0]

    lr = half(img)
    dn = half(depth[..., None])
    nv = half(normal)
    alb = half(albedo)
    mv = torch.zeros(2, lh, lw)
    val = half(valid[..., None])
    jit = torch.zeros(2, lh, lw)

    x = torch.cat([lr, dn, nv, alb, mv, val, jit], 0)[None].float()

    ck = torch.load(args.ckpt, map_location="cpu")
    use_xi = any(k.startswith("xi_enc") for k in ck["net"])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = NetLR(use_xi=use_xi).to(dev).half().eval()
    net.load_state_dict({k: v.half() for k, v in ck["net"].items()})

    with torch.no_grad(), torch.autocast(dev, dtype=torch.float16):
        pred, _ = net(x.to(dev).half())
    pred = pred.float()[0].clamp(0, 1).cpu().numpy().transpose(1, 2, 0)

    img = Image.fromarray((pred * 255 + 0.5).astype(np.uint8))
    if args.out_w and args.out_h and img.size != (args.out_w, args.out_h):
        img = img.resize((args.out_w, args.out_h), Image.LANCZOS)
    img.save(args.out)
    print("wrote", args.out, pred.shape)


if __name__ == "__main__":
    main()
