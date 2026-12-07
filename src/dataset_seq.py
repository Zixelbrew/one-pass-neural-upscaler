"""Sequence dataset for temporal EMA training.

The pair dataset gives (f-1, f) and mixes clips, so a latent that blends across
batches hops between scenes and explodes. This dataset yields T consecutive
frames from a single clip per sample, so the EMA state stays inside one shot.

Returns tensors shaped (T, C, H, W) for x / gt and (T, ...) for mv / valid.
"""
import os
import glob
import numpy as np
import torch
from torch.utils.data import Dataset

from dataset_lr import build_frame_input_lr, _DiskCache


class SequenceDatasetLR(Dataset):
    def __init__(self, root, cache_dir, crop=128, train=True, val_clips=6,
                 cache_clips=4, clip_range="", seq_len=4, stride=1):
        self.root = root
        self.cache_dir = cache_dir
        self.crop = crop
        self.train = train
        self.seq_len = seq_len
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
        self.nframes = []
        self.index = []
        for ci, c in enumerate(self.clips):
            n = len(glob.glob(os.path.join(c, "f*_gbuf.npz")))
            self.nframes.append(n)
            # a sample starts at s and takes seq_len frames
            for s in range(1, n - seq_len + 1, stride):
                self.index.append((ci, s))
        self.cache = _DiskCache(cache_dir, cache_clips)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        ci, s = self.index[i]
        name = os.path.basename(self.clips[ci])
        arr = self.cache.get(name)

        xs, gts, mvs, vals = [], [], [], []
        for t in range(s, s + self.seq_len):
            xs.append(arr["x"][t].float())
            gts.append(arr["gt"][t].float())
            mvs.append(arr["mv"][t].float())
            vals.append(arr["valid"][t].float())

        h, w = xs[0].shape[-2:]
        if self.train and self.crop and self.crop < min(h, w):
            ch = cw = self.crop
            y0 = int(np.random.randint(0, h - ch + 1))
            x0 = int(np.random.randint(0, w - cw + 1))
            xs = [a[:, y0:y0 + ch, x0:x0 + cw] for a in xs]
            gts = [a[:, 2 * y0:2 * (y0 + ch), 2 * x0:2 * (x0 + cw)] for a in gts]
            mvs = [a[:, 2 * y0:2 * (y0 + ch), 2 * x0:2 * (x0 + cw)] for a in mvs]
            vals = [a[:, 2 * y0:2 * (y0 + ch), 2 * x0:2 * (x0 + cw)] for a in vals]

        return dict(x=torch.stack(xs), gt=torch.stack(gts),
                    mv=torch.stack(mvs), valid=torch.stack(vals))


def build_loaders_seq(root, cache_dir, crop=128, batch=4, workers=0, val_clips=6,
                      cache_clips=4, clip_range="", seq_len=4):
    tr = SequenceDatasetLR(root, cache_dir, crop=crop, train=True,
                           val_clips=val_clips, cache_clips=cache_clips,
                           clip_range=clip_range, seq_len=seq_len)
    va = SequenceDatasetLR(root, cache_dir, crop=0, train=False,
                           val_clips=val_clips, cache_clips=1,
                           clip_range=clip_range, seq_len=seq_len)
    sampler = torch.utils.data.RandomSampler(tr)
    tl = torch.utils.data.DataLoader(tr, batch_size=batch, sampler=sampler,
                                     num_workers=workers, drop_last=True,
                                     persistent_workers=workers > 0)
    vl = torch.utils.data.DataLoader(va, batch_size=1, shuffle=False, num_workers=0)
    return tl, vl
