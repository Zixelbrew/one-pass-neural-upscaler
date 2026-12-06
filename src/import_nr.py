"""Convert an nr-record recording into this project's frame format.

nr-record (Apex Compute, github.com/apex-compute/ANR) captures the exact inputs
a game hands to DLSS/FSR/XeSS: color, depth, motion vectors, and with ray
reconstruction also normals and albedo. That is the same G-buffer our Blender
generator produces, but from real games - which is what the model needs.

We do not re-implement their decoder: `nr-record decode` writes raw texels per
role, and a few things about the format are only in their C++ headers. The
binary ships with the nr-record release, so we shell out to it.

Usage:
  python src/import_nr.py --rec "C:/Users/.../nr-record/2026-12-06-..." \
      --out data/nr/clip0000 --layers 2
"""
import os
import sys
import json
import glob
import shutil
import argparse
import subprocess
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_TOOL = os.path.join(REPO, "_anr", "nr", "nr-record-1.2-windows", "tools", "nr-record.exe")


def run_tool(tool, *args):
    r = subprocess.run([tool, *args], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"nr-record {args[0]} failed: {r.stderr[:500]}")
    return r.stdout


def read_record(rec):
    info = run_tool(TOOL, "info", rec)
    return json.loads(info)


def decode_frame(rec, idx, tmpdir):
    out = os.path.join(tmpdir, f"f{idx:05d}")
    os.makedirs(out, exist_ok=True)
    run_tool(TOOL, "decode", rec, "--frame", str(idx), "--out", out)
    return out


def load_role(frame_dir, role, width, height, channels, kinds):
    """Read one decoded role file into an (H,W,C) float32 array in [0,1] or raw."""
    path = glob.glob(os.path.join(frame_dir, role + "*"))
    if not path:
        return None
    path = path[0]
    kind0 = kinds & 0xFF
    if kind0 == 0:            # UNORM
        bits = kind0 & 0x1F
        dt = np.uint8 if bits <= 8 else np.uint16
        a = np.fromfile(path, dtype=dt)
        a = a.reshape(height, width, channels).astype(np.float32)
        return a / (2**bits - 1)
    if kind0 == (1 << 5):     # FP16
        a = np.fromfile(path, dtype=np.float16).reshape(height, width, channels)
        return a.astype(np.float32)
    a = np.fromfile(path, dtype=np.float32).reshape(height, width, channels)
    return a


def main():
    global TOOL
    ap = argparse.ArgumentParser()
    ap.add_argument("--rec", required=True, help="recording folder")
    ap.add_argument("--out", required=True, help="output clip folder (our format)")
    ap.add_argument("--tool", default=DEFAULT_TOOL)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--layers", type=int, default=0, help="for videos, not recordings")
    args = ap.parse_args()
    TOOL = args.tool
    if not os.path.exists(TOOL):
        raise SystemExit(f"nr-record.exe not found at {TOOL}")

    rec = read_record(args.rec)
    print("recording:", json.dumps({k: rec[k] for k in
          ("format", "feature", "source", "width", "height", "frames") if k in rec}, indent=2))
    textures = {t["role"]: t for t in rec["textures"]}
    print("roles:", sorted(textures))

    need = [r for r in ("color", "hudless", "depth", "motion", "normals",
                        "diffuse_albedo", "specular_albedo", "output") if r in textures]
    missing = [r for r in ("depth", "motion") if r not in textures]
    if missing:
        raise SystemExit(f"recording lacks {missing}; need at least SR with depth+motion")

    os.makedirs(args.out, exist_ok=True)
    tmp = os.path.join(args.out, "_dec")
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp, exist_ok=True)

    n = rec.get("frames", 0)
    if args.max_frames:
        n = min(n, args.max_frames)
    print(f"decoding {n} frames -> {args.out}")

    frames = []
    for i in range(n):
        fd = decode_frame(args.rec, i, tmp)
        entry = {}
        for role in need:
            t = textures[role]
            arr = load_role(fd, role, t["width"], t["height"],
                            t["channels"], t["kinds"])
            entry[role] = arr
        frames.append(entry)
        print(f"  frame {i}: " + ", ".join(f"{k}{v.shape}" for k, v in entry.items() if v is not None))

    # save as one npz in a layout close to our lr/*.npz
    out_npz = os.path.join(args.out, "nr_frames.npz")
    np.savez(out_npz, **{k: np.stack([f[k] for f in frames if f[k] is not None])
                         for k in need if frames[0].get(k) is not None})
    print("wrote", out_npz)
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
