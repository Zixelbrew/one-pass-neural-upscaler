"""Dataset: pairs of consecutive frames from Blender-generated clips.

Each sample returns (x_prev, x_cur, gt_prev, gt_cur, mv_cur, valid_cur).
Crop is shared between the two frames so temporal loss is aligned.
"""
import os
import glob
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

NEAR, FAR = 0.1, 100.0


def tonemap_np(x):
    """Reinhard-style compression of linear HDR into [0,1).

    The renderer produces linear radiance (up to ~7.0 on bright lights), while
    the network head clamps to [0,1]. Without this, ~10% of pixels are
    unreachable and the loss never converges there.
    """
    return (1.0 - np.exp(-np.maximum(x, 0.0))).astype(np.float32)
LOG_NEAR = np.log(NEAR)
LOG_SPAN = np.log(FAR) - LOG_NEAR


def depth_to_norm(d):
    """Log depth -> [0,1], 1 = near, 0 = far/invalid. Log keeps mid-range usable."""
    d = np.where(d > 1e5, 0.0, d).astype(np.float32)
    valid = (d > 0).astype(np.float32)
    d = np.clip(d, NEAR, FAR)
    n = 1.0 - (np.log(d) - LOG_NEAR) / LOG_SPAN
    return np.clip(n, 0, 1) * valid, valid


def normals_view(nw, cam_mat):
    R = np.array(cam_mat, dtype=np.float32)[:3, :3]
    h, w, _ = nw.shape
    return (nw.reshape(-1, 3) @ R).reshape(h, w, 3)


class ClipCache:
    """Tiny LRU of decoded clips: avoids re-reading npz every sample."""

    def __init__(self, max_clips=6):
        self.max = max_clips
        self.order = []
        self.data = {}

    def get(self, clip_dir, key):
        if key in self.data:
            self.order.remove(key)
            self.order.append(key)
            return self.data[key]
        frames = sorted(glob.glob(os.path.join(clip_dir, "f*_gbuf.npz")))
        arrs = []
        for gp in frames:
            fid = os.path.basename(gp).split("_")[0]
            lp = os.path.join(clip_dir, f"{fid}_lr.npz")
            g = np.load(gp)
            l = np.load(lp)
            arrs.append(dict(
                gt=g["gt"].astype(np.float32),
                depth=g["depth"].astype(np.float32),
                normal=g["normal"].astype(np.float32),
                albedo=g["albedo"].astype(np.float32),
                mv=g["mv"].astype(np.float32),
                cam_mat=g["cam_mat"].astype(np.float32),
                lr=l["lr"].astype(np.float32),
                jitter=l["jitter"].astype(np.float32),
            ))
        self.data[key] = arrs
        self.order.append(key)
        if len(self.order) > self.max:
            old = self.order.pop(0)
            self.data.pop(old, None)
        return arrs


def build_frame_input(fr):
    """Build the 15-channel conditioning for one frame -> (15,H,W)."""
    gt_np = tonemap_np(fr["gt"])
    gt = gt_np
    H, W, _ = gt.shape
    lr = torch.from_numpy(tonemap_np(fr["lr"])).permute(2, 0, 1)[None]
    lr_up = F.interpolate(lr, size=(H, W), mode="bicubic", align_corners=False)[0]

    jx, jy = float(fr["jitter"][0]), float(fr["jitter"][1])
    if abs(jx) > 1e-6 or abs(jy) > 1e-6:
        theta = torch.tensor([[[1, 0, -2.0 * jx / W],
                               [0, 1, -2.0 * jy / H]]], dtype=torch.float32)
        grid = F.affine_grid(theta, (1, 3, H, W), align_corners=False)
        lr_up = F.grid_sample(lr_up[None], grid, align_corners=False,
                              padding_mode="border")[0]

    dn, valid_d = depth_to_norm(fr["depth"])
    nv = normals_view(fr["normal"], fr["cam_mat"])
    alb = np.clip(fr["albedo"], 0, 1)
    mv = fr["mv"]
    mag = np.sqrt((mv ** 2).sum(-1))
    valid_mv = ((mag < 0.5 * H) & (valid_d > 0)).astype(np.float32)

    jit = np.zeros((H, W, 2), np.float32)
    jit[..., 0] = jx / W
    jit[..., 1] = jy / H

    x = np.concatenate([
        lr_up.numpy().transpose(1, 2, 0),
        dn[..., None],
        nv,
        alb,
        mv,
        valid_mv[..., None],
        jit,
    ], axis=-1)
    return torch.from_numpy(x).permute(2, 0, 1).float(),         torch.from_numpy(gt).permute(2, 0, 1).float(),         torch.from_numpy(mv).permute(2, 0, 1).float(),         torch.from_numpy(valid_mv)[None].float()


class PairDataset(Dataset):
    def __init__(self, root, crop=256, train=True, val_clips=6, cache_clips=6,
                 clip_range=""):
        self.root = root
        self.crop = crop
        self.train = train
        clips = sorted(glob.glob(os.path.join(root, "clip*")))
        clips = [c for c in clips if os.path.exists(os.path.join(c, "done.txt"))]
        if clip_range:
            a, b = clip_range.split(":")
            clips = [c for c in clips if a <= os.path.basename(c)[4:8] < b]
        if not clips:
            raise RuntimeError(f"no finished clips under {root}")
        # split by clip, never by frame (avoid leakage)
        if val_clips > 0 and len(clips) > val_clips + 1:
            val = clips[-val_clips:]
            tr = clips[:-val_clips]
            self.clips = tr if train else val
        else:
            self.clips = clips
        self.index = []
        for ci, c in enumerate(self.clips):
            n = len(glob.glob(os.path.join(c, "f*_gbuf.npz")))
            for f in range(1, n):  # pairs (f-1, f)
                self.index.append((ci, f))
        self.cache = ClipCache(cache_clips)

    def __len__(self):
        return len(self.index)

    def _frame_inputs(self, fr):
        return build_frame_input(fr)

    def __getitem__(self, i):
        ci, f = self.index[i]
        clip_dir = self.clips[ci]
        frames = self.cache.get(clip_dir, clip_dir)
        prev, cur = frames[f - 1], frames[f]

        x_prev, gt_prev, _, _ = self._frame_inputs(prev)
        x_cur, gt_cur, mv, valid = self._frame_inputs(cur)

        H, W = gt_cur.shape[-2:]
        if self.train and self.crop and self.crop < min(H, W):
            ch = cw = self.crop
            y0 = np.random.randint(0, H - ch + 1)
            x0 = np.random.randint(0, W - cw + 1)
            x_prev = x_prev[:, y0:y0 + ch, x0:x0 + cw]
            x_cur = x_cur[:, y0:y0 + ch, x0:x0 + cw]
            gt_prev = gt_prev[:, y0:y0 + ch, x0:x0 + cw]
            gt_cur = gt_cur[:, y0:y0 + ch, x0:x0 + cw]
            mv = mv[:, y0:y0 + ch, x0:x0 + cw]
            valid = valid[:, y0:y0 + ch, x0:x0 + cw]
            # mv is in full-frame pixel units; crop only changes origin
        else:
            # eval: bottom-crop would change resolution, so center-crop to multiple of 16
            pass
        return dict(x_prev=x_prev, x=x_cur, gt_prev=gt_prev, gt=gt_cur,
                    mv=mv, valid=valid)


class ClipGroupedSampler(torch.utils.data.Sampler):
    """Shuffle clips, then frames inside each clip.

    Keeps the clip cache hot: a clip is decoded once and yields ~47 pairs
    instead of being re-read on every sample.
    """

    def __init__(self, dataset):
        self.by_clip = {}
        for i, (ci, f) in enumerate(dataset.index):
            self.by_clip.setdefault(ci, []).append(i)
        self.clips = list(self.by_clip.keys())

    def __iter__(self):
        clips = list(self.clips)
        np.random.shuffle(clips)
        for c in clips:
            idx = list(self.by_clip[c])
            np.random.shuffle(idx)
            yield from idx

    def __len__(self):
        return sum(len(v) for v in self.by_clip.values())


def build_loaders(root, crop=256, batch=8, workers=0, val_clips=6, cache_clips=3,
                  clip_range=""):
    tr = PairDataset(root, crop=crop, train=True, val_clips=val_clips,
                     cache_clips=cache_clips, clip_range=clip_range)
    va = PairDataset(root, crop=480, train=False, val_clips=val_clips,
                     cache_clips=1, clip_range=clip_range)
    sampler = ClipGroupedSampler(tr)
    tl = torch.utils.data.DataLoader(tr, batch_size=batch, sampler=sampler,
                                     num_workers=workers, drop_last=True,
                                     persistent_workers=workers > 0)
    vl = torch.utils.data.DataLoader(va, batch_size=1, shuffle=False,
                                     num_workers=0)
    return tl, vl
