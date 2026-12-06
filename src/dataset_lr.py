"""Dataset for the LR-path upscaler.

Same clips as dataset.py, but the conditioning is assembled at low resolution:
the network sees (H/2, W/2) and the ground truth stays at (H, W). Motion
vectors are rescaled to LR pixels; all other G-buffer passes are area-averaged.
"""
import glob
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from dataset import (NEAR, FAR, LOG_NEAR, LOG_SPAN, tonemap_np, depth_to_norm,
                     normals_view, ClipCache, ClipGroupedSampler)


def build_frame_input_lr(fr):
    """LR conditioning -> (15,H/2,W/2), HR target -> (3,H,W), mv, valid."""
    gt_np = tonemap_np(fr["gt"])
    gt = gt_np
    H, W, _ = gt.shape
    h, w = H // 2, W // 2

    lr = torch.from_numpy(tonemap_np(fr["lr"])).permute(2, 0, 1)[None]      # (1,3,h,w)

    jx, jy = float(fr["jitter"][0]), float(fr["jitter"][1])
    if abs(jx) > 1e-6 or abs(jy) > 1e-6:
        theta = torch.tensor([[[1, 0, -2.0 * jx / W],
                               [0, 1, -2.0 * jy / H]]], dtype=torch.float32)
        grid = F.affine_grid(theta, (1, 3, H, W), align_corners=False)
        # shift the low-res frame in *its own* pixel grid (half the displacement)
        theta_lr = torch.tensor([[[1, 0, -jx / (W / 2) * 1.0],
                                  [0, 1, -jy / (H / 2) * 1.0]]], dtype=torch.float32)
        grid_lr = F.affine_grid(theta_lr, (1, 3, h, w), align_corners=False)
        lr = F.grid_sample(lr, grid_lr, align_corners=False, padding_mode="border")

    dn, valid_d = depth_to_norm(fr["depth"])
    nv = normals_view(fr["normal"], fr["cam_mat"])
    alb = np.clip(fr["albedo"], 0, 1)
    mv = fr["mv"]
    mag = np.sqrt((mv ** 2).sum(-1))
    valid_mv = ((mag < 0.5 * H) & (valid_d > 0)).astype(np.float32)

    def to_lr(a):
        """(H,W,C) numpy -> (C,h,w) tensor, area-averaged by 2."""
        t = torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1)[None]
        return F.interpolate(t, size=(h, w), mode="area")[0]

    dn_lr = to_lr(dn[..., None])
    nv_lr = to_lr(nv)
    alb_lr = to_lr(alb)
    mv_lr = to_lr(mv) / 2.0          # full-res pixels -> LR pixels
    val_lr = to_lr(valid_mv[..., None])

    jit = np.zeros((h, w, 2), np.float32)
    jit[..., 0] = jx / W
    jit[..., 1] = jy / H

    x = torch.cat([lr[0], dn_lr, nv_lr, alb_lr, mv_lr, val_lr,
                   torch.from_numpy(jit).permute(2, 0, 1)], 0)
    return (x.float(),
            torch.from_numpy(gt).permute(2, 0, 1).float(),
            torch.from_numpy(mv).permute(2, 0, 1).float(),      # HR units, for warping
            torch.from_numpy(valid_mv)[None].float())


class ClipCacheLR:
    """Pre-computes the LR conditioning for a whole clip, once.

    build_frame_input_lr does tonemap + log-depth + normal rotation + four
    resizes per frame. Doing that inside the training loop costs more than the
    GPU work, so we pay it once per clip and keep tensors in RAM (~300 MB/clip).
    """

    def __init__(self, max_clips=6):
        self.max = max_clips
        self.order = []
        self.data = {}

    def get(self, clip_dir):
        if clip_dir in self.data:
            self.order.remove(clip_dir)
            self.order.append(clip_dir)
            return self.data[clip_dir]
        frames = sorted(glob.glob(os.path.join(clip_dir, "f*_gbuf.npz")))
        out = []
        for gp in frames:
            fid = os.path.basename(gp).split("_")[0]
            g = np.load(gp)
            l = np.load(os.path.join(clip_dir, f"{fid}_lr.npz"))
            fr = dict(
                gt=g["gt"].astype(np.float32),
                depth=g["depth"].astype(np.float32),
                normal=g["normal"].astype(np.float32),
                albedo=g["albedo"].astype(np.float32),
                mv=g["mv"].astype(np.float32),
                cam_mat=g["cam_mat"].astype(np.float32),
                lr=l["lr"].astype(np.float32),
                jitter=l["jitter"].astype(np.float32),
            )
            out.append(build_frame_input_lr(fr))
        self.data[clip_dir] = out
        self.order.append(clip_dir)
        if len(self.order) > self.max:
            old = self.order.pop(0)
            self.data.pop(old, None)
        return out


class PairDatasetLR(Dataset):
    def __init__(self, root, crop=128, train=True, val_clips=6, cache_clips=4,
                 clip_range=""):
        self.root = root
        self.crop = crop                     # in LR pixels
        self.train = train
        clips = sorted(glob.glob(os.path.join(root, "clip*")))
        clips = [c for c in clips if os.path.exists(os.path.join(c, "done.txt"))]
        if clip_range:
            a, b = clip_range.split(":")
            clips = [c for c in clips if a <= os.path.basename(c)[4:8] < b]
        if not clips:
            raise RuntimeError(f"no finished clips under {root}")
        if val_clips > 0 and len(clips) > val_clips + 1:
            val = clips[-val_clips:]
            self.clips = clips[:-val_clips] if train else val
        else:
            self.clips = clips
        self.index = []
        for ci, c in enumerate(self.clips):
            n = len(glob.glob(os.path.join(c, "f*_gbuf.npz")))
            for f in range(1, n):
                self.index.append((ci, f))
        self.cache = ClipCacheLR(cache_clips)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        ci, f = self.index[i]
        clip_dir = self.clips[ci]
        frames = self.cache.get(clip_dir)
        x_prev, gt_prev, _, _ = frames[f - 1]
        x_cur, gt_cur, mv, valid = frames[f]

        H, W = gt_cur.shape[-2:]
        h, w = x_cur.shape[-2:]
        if self.train and self.crop and self.crop < min(h, w):
            ch = cw = self.crop
            y0 = int(np.random.randint(0, h - ch + 1))
            x0 = int(np.random.randint(0, w - cw + 1))
            x_prev = x_prev[:, y0:y0 + ch, x0:x0 + cw]
            x_cur = x_cur[:, y0:y0 + ch, x0:x0 + cw]
            # same window in HR coordinates for the targets and mv
            gt_prev = gt_prev[:, 2 * y0:2 * (y0 + ch), 2 * x0:2 * (x0 + cw)]
            gt_cur = gt_cur[:, 2 * y0:2 * (y0 + ch), 2 * x0:2 * (x0 + cw)]
            mv = mv[:, 2 * y0:2 * (y0 + ch), 2 * x0:2 * (x0 + cw)]
            valid = valid[:, 2 * y0:2 * (y0 + ch), 2 * x0:2 * (x0 + cw)]
        return dict(x_prev=x_prev, x=x_cur, gt_prev=gt_prev, gt=gt_cur,
                    mv=mv, valid=valid)


def build_loaders_lr(root, crop=128, batch=8, workers=4, val_clips=6,
                     cache_clips=4, clip_range=""):
    tr = PairDatasetLR(root, crop=crop, train=True, val_clips=val_clips,
                       cache_clips=cache_clips, clip_range=clip_range)
    va = PairDatasetLR(root, crop=0, train=False, val_clips=val_clips,
                       cache_clips=1, clip_range=clip_range)
    sampler = ClipGroupedSampler(tr)
    tl = torch.utils.data.DataLoader(tr, batch_size=batch, sampler=sampler,
                                     num_workers=workers, drop_last=True,
                                     persistent_workers=workers > 0)
    vl = torch.utils.data.DataLoader(va, batch_size=1, shuffle=False,
                                     num_workers=0)
    return tl, vl


class _DiskCache:
    """Keeps decoded clips in RAM; reads the precomputed npz otherwise."""

    def __init__(self, cache_dir, max_clips=4):
        self.dir = cache_dir
        self.max = max_clips
        self.order = []
        self.data = {}

    def get(self, name):
        if name in self.data:
            self.order.remove(name)
            self.order.append(name)
            return self.data[name]
        z = np.load(os.path.join(self.dir, f"{name}.npz"))
        arr = dict(x=torch.from_numpy(z["x"]), gt=torch.from_numpy(z["gt"]),
                   mv=torch.from_numpy(z["mv"]), valid=torch.from_numpy(z["valid"]))
        self.data[name] = arr
        self.order.append(name)
        if len(self.order) > self.max:
            self.data.pop(self.order.pop(0), None)
        return arr


class CachedPairDatasetLR(Dataset):
    """Same pairs, but conditioning is read from prep_lr_cache output."""

    def __init__(self, root, cache_dir, crop=128, train=True, val_clips=6,
                 cache_clips=4, clip_range=""):
        self.root = root
        self.cache_dir = cache_dir
        self.crop = crop
        self.train = train
        clips = sorted(glob.glob(os.path.join(root, "clip*")))
        clips = [c for c in clips if os.path.exists(os.path.join(c, "done.txt"))]
        if clip_range:
            a, b = clip_range.split(":")
            clips = [c for c in clips if a <= os.path.basename(c)[4:8] < b]
        if not clips:
            raise RuntimeError(f"no finished clips under {root}")
        if val_clips > 0 and len(clips) > val_clips + 1:
            self.clips = clips[:-val_clips] if train else clips[-val_clips:]
        else:
            self.clips = clips
        self.index = []
        for ci, c in enumerate(self.clips):
            n = len(glob.glob(os.path.join(c, "f*_gbuf.npz")))
            for f in range(1, n):
                self.index.append((ci, f))
        self.cache = _DiskCache(cache_dir, cache_clips)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        ci, f = self.index[i]
        name = os.path.basename(self.clips[ci])
        arr = self.cache.get(name)
        x_prev = arr["x"][f - 1].float()
        x_cur = arr["x"][f].float()
        gt_prev = arr["gt"][f - 1].float()
        gt_cur = arr["gt"][f].float()
        mv = arr["mv"][f].float()
        valid = arr["valid"][f].float()

        h, w = x_cur.shape[-2:]
        if self.train and self.crop and self.crop < min(h, w):
            ch = cw = self.crop
            y0 = int(np.random.randint(0, h - ch + 1))
            x0 = int(np.random.randint(0, w - cw + 1))
            x_prev = x_prev[:, y0:y0 + ch, x0:x0 + cw]
            x_cur = x_cur[:, y0:y0 + ch, x0:x0 + cw]
            gt_prev = gt_prev[:, 2 * y0:2 * (y0 + ch), 2 * x0:2 * (x0 + cw)]
            gt_cur = gt_cur[:, 2 * y0:2 * (y0 + ch), 2 * x0:2 * (x0 + cw)]
            mv = mv[:, 2 * y0:2 * (y0 + ch), 2 * x0:2 * (x0 + cw)]
            valid = valid[:, 2 * y0:2 * (y0 + ch), 2 * x0:2 * (x0 + cw)]
        return dict(x_prev=x_prev, x=x_cur, gt_prev=gt_prev, gt=gt_cur,
                    mv=mv, valid=valid)


def build_loaders_cached(root, cache_dir, crop=128, batch=8, workers=0,
                         val_clips=6, cache_clips=4, clip_range=""):
    tr = CachedPairDatasetLR(root, cache_dir, crop=crop, train=True,
                             val_clips=val_clips, cache_clips=cache_clips,
                             clip_range=clip_range)
    va = CachedPairDatasetLR(root, cache_dir, crop=0, train=False,
                             val_clips=val_clips, cache_clips=1,
                             clip_range=clip_range)
    sampler = ClipGroupedSampler(tr)
    tl = torch.utils.data.DataLoader(tr, batch_size=batch, sampler=sampler,
                                     num_workers=workers, drop_last=True,
                                     persistent_workers=workers > 0)
    vl = torch.utils.data.DataLoader(va, batch_size=1, shuffle=False, num_workers=0)
    return tl, vl
