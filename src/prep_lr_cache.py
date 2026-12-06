"""Pre-compute the LR conditioning for every frame and store it on disk.

The training loop was spending more time in numpy preprocessing (tonemap, log
depth, normal rotation, four resizes) than on the GPU. This script does that
work once and writes compact fp16 tensors, so training just reads them.

Layout: data/lr_cache/clipXXXX.npz with arrays
    x      (N,15,180,320) fp16
    gt     (N,3,360,640)  fp16
    mv     (N,2,360,640)  fp16
    valid  (N,1,360,640)  fp16
"""
import os
import sys
import glob
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset_lr import build_frame_input_lr

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(REPO, "data", "train"))
    ap.add_argument("--out", default=os.path.join(REPO, "data", "lr_cache"))
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    clips = sorted(glob.glob(os.path.join(args.data, "clip*")))
    clips = [c for c in clips if os.path.exists(os.path.join(c, "done.txt"))]
    if args.limit:
        clips = clips[:args.limit]
    print(f"{len(clips)} clips -> {args.out}")

    for i, cdir in enumerate(clips):
        name = os.path.basename(cdir)
        dst = os.path.join(args.out, f"{name}.npz")
        if os.path.exists(dst):
            print(f"  [{i+1}/{len(clips)}] {name} exists, skip", flush=True)
            continue
        frames = sorted(glob.glob(os.path.join(cdir, "f*_gbuf.npz")))
        xs, gts, mvs, vals = [], [], [], []
        for gp in frames:
            fid = os.path.basename(gp).split("_")[0]
            g = np.load(gp)
            l = np.load(os.path.join(cdir, f"{fid}_lr.npz"))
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
            x, gt, mv, valid = build_frame_input_lr(fr)
            xs.append(x.numpy().astype(np.float16))
            gts.append(gt.numpy().astype(np.float16))
            mvs.append(mv.numpy().astype(np.float16))
            vals.append(valid.numpy().astype(np.float16))
        np.savez(dst, x=np.stack(xs), gt=np.stack(gts),
                            mv=np.stack(mvs), valid=np.stack(vals))
        mb = os.path.getsize(dst) / 1024**2
        print(f"  [{i+1}/{len(clips)}] {name} {len(frames)} frames, {mb:.0f} MB", flush=True)

    print("done")


if __name__ == "__main__":
    main()
