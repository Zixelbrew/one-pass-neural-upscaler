"""Encode the upscaled PNG frames into an MP4.

Called by the Blender add-on with the venv Python, because that is where
imageio-ffmpeg lives.

Usage: make_video.py <frames_dir> <fps> <output.mp4>
"""
import glob
import os
import subprocess
import sys

import imageio_ffmpeg


def main():
    if len(sys.argv) < 4:
        print("usage: make_video.py <dir> <fps> <out.mp4>")
        return 1
    frames_dir, fps, out = sys.argv[1], sys.argv[2], sys.argv[3]
    frames = sorted(glob.glob(os.path.join(frames_dir, "frame_*.png")))
    if not frames:
        print("no frames")
        return 1

    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(), "-y",
        "-framerate", fps,
        "-i", os.path.join(frames_dir, "frame_%04d.png"),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
        out,
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print((r.stderr or "")[-400:])
        return 1
    print(f"{len(frames)} frames -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
