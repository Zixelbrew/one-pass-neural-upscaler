"""Visual sanity check: build a preview grid from one generated frame."""
import os
import sys
import numpy as np
from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLIP = sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO, "data", "_test", "clip0000")
FRAME = sys.argv[2] if len(sys.argv) > 2 else "0001"
OUT = sys.argv[3] if len(sys.argv) > 3 else os.path.join(REPO, "samples", "preview.png")


def to8(x):
    x = np.clip(x, 0, 1)
    return (x * 255 + 0.5).astype(np.uint8)


def normals_to_view(nw, cam_mat):
    R = np.array(cam_mat, dtype=np.float32)[:3, :3]
    h, w, _ = nw.shape
    return (nw.reshape(-1, 3) @ R).reshape(h, w, 3)


def colorize_vec(mv):
    mag = np.sqrt((mv ** 2).sum(-1))
    m = mag / (mag.max() + 1e-8)
    ang = (np.arctan2(mv[..., 1], mv[..., 0]) + np.pi) / (2 * np.pi)
    import colorsys
    hsv = np.stack([ang, np.ones_like(ang) * 0.8, m], axis=-1)
    rgb = np.zeros_like(hsv)
    for y in range(0, hsv.shape[0]):
        pass
    # vectorized hsv->rgb
    h6 = hsv[..., 0] * 6
    i = np.floor(h6).astype(int) % 6
    f = h6 - np.floor(h6)
    v = hsv[..., 2]
    p = v * (1 - hsv[..., 1])
    q = v * (1 - f * hsv[..., 1])
    t = v * (1 - (1 - f) * hsv[..., 1])
    r = np.choose(i, [v, q, p, p, t, v])
    g = np.choose(i, [t, v, v, q, p, p])
    b = np.choose(i, [p, p, t, v, v, q])
    return np.stack([r, g, b], -1)


g = np.load(os.path.join(CLIP, f"f{FRAME}_gbuf.npz"))
lr = np.load(os.path.join(CLIP, f"f{FRAME}_lr.npz"))

gt = 1.0 - np.exp(-np.maximum(g["gt"].astype(np.float32), 0.0))
depth = g["depth"].astype(np.float32)
nrm_w = g["normal"].astype(np.float32)
alb = g["albedo"].astype(np.float32)
mv = g["mv"].astype(np.float32)
cam = g["cam_mat"]
lr_img = 1.0 - np.exp(-np.maximum(lr["lr"].astype(np.float32), 0.0))

H, W, _ = gt.shape
print("gt", gt.shape, gt.min(), gt.max())
print("depth", depth.shape, "finite", np.isfinite(depth).all(),
      "min", depth[depth > 0].min() if (depth > 0).any() else None,
      "max_valid", depth[depth < 1e6].max() if (depth < 1e6).any() else None,
      "invalid frac", float((depth >= 1e6).mean()))
print("normal", nrm_w.shape, nrm_w.min(), nrm_w.max())
print("albedo", alb.shape, alb.min(), alb.max())
print("mv", mv.shape, "absmean", np.abs(mv).mean(), "max", np.abs(mv).max())
print("lr", lr_img.shape)

nrm_v = normals_to_view(nrm_w, cam)
nrm_vis = to8(nrm_v * 0.5 + 0.5)
alb_vis = to8(np.clip(alb, 0, 1))
depth_vis = depth.copy()
depth_vis[depth_vis >= 1e6] = 0
inv = np.zeros_like(depth_vis)
m = depth_vis > 0
inv[m] = 1.0 / depth_vis[m]
inv = np.clip(inv / (inv.max() + 1e-8), 0, 1) ** 0.5
depth_vis = to8(np.repeat(inv[..., None], 3, -1))

mv_vis = to8(colorize_vec(np.repeat(mv, 1, axis=0)))
lr_up = np.array(Image.fromarray(to8(lr_img)).resize((W, H), Image.BICUBIC), dtype=np.float32) / 255.0
lr_vis = to8(lr_up)

gt_vis = to8(gt)
tiles = [("gt", gt_vis), ("lr_up", lr_vis), ("depth", depth_vis),
         ("normal_view", nrm_vis), ("albedo", alb_vis), ("mv", mv_vis)]
pad = 4
cols = 3
rows = 2
tw, th = W, H
canvas = np.zeros((rows * (th + pad) + pad, cols * (tw + pad) + pad, 3), np.uint8)
canvas[:] = 30
for i, (name, img) in enumerate(tiles):
    r, c = divmod(i, cols)
    y = pad + r * (th + pad)
    x = pad + c * (tw + pad)
    canvas[y:y + th, x:x + tw] = img
    print(f"  tile {i}: {name} at ({x},{y})")

os.makedirs(os.path.dirname(OUT), exist_ok=True)
Image.fromarray(canvas).save(OUT)
print("saved", OUT)
