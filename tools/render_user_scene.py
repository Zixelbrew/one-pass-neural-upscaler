"""Render a user .blend into this project's frame format.

Opens the scene, renders one frame twice - full quality with the G-buffer, and
half resolution at 2 samples with a subpixel jitter - and writes the same npz
files the Blender generator produces, so the rest of the pipeline (dataset,
eval, compare) works unchanged.

The user's file is never saved.

Usage:
  blender -b scene.blend --python tools/render_user_scene.py -- \
      --out data/user/clip0900 --frames 1,60,120 --res 640x360
"""
import bpy
import sys
import os
import argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from gen_dataset import make_compositor, enable_passes, read_exr

MODEL_PASSES = ["Image", "Depth", "Normal", "Vector", "Diffuse Color"]


def get_args():
    argv = sys.argv
    argv = argv[argv.index("--") + 1:] if "--" in argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", default="1", help="comma separated frame numbers")
    ap.add_argument("--res", default="640x360")
    ap.add_argument("--gt-samples", type=int, default=64)
    ap.add_argument("--lr-samples", type=int, default=2)
    ap.add_argument("--lr-scale", type=float, default=0.5)
    return ap.parse_args(argv)


def main():
    a = get_args()
    a.out = os.path.abspath(a.out)
    os.makedirs(a.out, exist_ok=True)
    sc = bpy.context.scene
    w, h = [int(v) for v in a.res.split("x")]
    lw, lh = int(w * a.lr_scale), int(h * a.lr_scale)
    frames = [int(f) for f in a.frames.split(",")]

    sc.render.use_motion_blur = False

    tmp = os.path.join(a.out, "_tmp")
    os.makedirs(tmp, exist_ok=True)
    vl = bpy.context.view_layer
    cam = sc.camera
    if cam is None:
        raise SystemExit("scene has no camera")

    for f in frames:
        sc.frame_set(f)
        cam.data.shift_x = 0.0
        cam.data.shift_y = 0.0

        sc.render.resolution_x, sc.render.resolution_y = w, h
        sc.eevee.taa_render_samples = a.gt_samples
        enable_passes(vl, MODEL_PASSES)
        make_compositor(sc, MODEL_PASSES, tmp + "/", "full")
        bpy.ops.render.render(write_still=True)
        exr = os.path.join(tmp, "full.exr")
        if not os.path.exists(exr):
            raise RuntimeError("no exr produced for the full pass")
        d = read_exr(exr)
        np.savez(
            os.path.join(a.out, f"f{f:04d}_gbuf.npz"),
            gt=d["image"][..., :3].astype(np.float16),
            depth=d["depth"].astype(np.float16),
            normal=d["normal"].astype(np.float32),
            albedo=d["albedo"][..., :3].astype(np.float32),
            mv=d["mv"].astype(np.float16),
            cam_mat=np.array(cam.matrix_world),
            cam_lens=np.float32(cam.data.lens),
        )
        os.remove(exr)

        sc.render.resolution_x, sc.render.resolution_y = lw, lh
        sc.eevee.taa_render_samples = a.lr_samples
        enable_passes(vl, ["Image"])
        make_compositor(sc, ["Image"], tmp + "/", "lr")
        cam.data.shift_x = 0.5 / lw
        cam.data.shift_y = 0.5 / lh
        bpy.ops.render.render(write_still=True)
        exr_lr = os.path.join(tmp, "lr.exr")
        dl = read_exr(exr_lr)
        np.savez(
            os.path.join(a.out, f"f{f:04d}_lr.npz"),
            lr=dl["image"][..., :3].astype(np.float16),
            jitter=np.array([0.5, 0.5], dtype=np.float32),
        )
        cam.data.shift_x = 0.0
        cam.data.shift_y = 0.0
        os.remove(exr_lr)
        print(f"FRAME {f} done: {w}x{h} gt, {lw}x{lh} lr")

    open(os.path.join(a.out, "done.txt"), "w").write("ok\n")
    print("ALL DONE")


main()
