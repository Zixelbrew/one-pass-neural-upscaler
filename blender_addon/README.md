# Neural Upscale for Blender

Fast preview renders: the add-on renders a frame at half resolution with few
samples, feeds the G-buffer passes to the network, and writes the upscaled
result. Use it for previews and animation drafts, not for final frames.

## Install

1. **Blender 4.2+** (tested on 5.3).
2. `Edit > Preferences > Add-ons > Install from Disk` and pick `neural_upscale.zip`.
3. Enable the checkbox next to **Neural Upscale**.
4. In the add-on preferences set:
   - **Checkpoint** — path to `lr_final.pt`
   - **Python (with torch)** — the `python.exe` from this repo's `.venv`
   - **Repository folder** — the folder that contains `src/`

The Python and repository paths are needed because the network runs outside
Blender (Blender's own Python has no PyTorch).

## Use

`Properties > Render > Neural Upscale`:

| button | what it does |
|---|---|
| **Fast Render** | one frame: half res, 2 samples, upscale, show result, save PNG |
| **Upscale Animation** | every frame of the range into the output folder |

Settings: **Render resolution %** (50% is native 2x; 25% renders four times
smaller and is much faster but softer), samples (default 2), output folder,
and **Also write an MP4** - encodes the frames into `preview.mp4` when the
range finishes. Frames are always written as PNG, because that is what you
want for compositing; the video is a convenience.

## What it needs from the scene

The add-on enables the passes itself: Image, Depth, Normal, Diffuse Color.
They exist in both EEVEE and Cycles. Nothing else has to be configured.

## Speed

Measured on an RTX 3060 with a Minecraft-style scene (2303 objects):

| | time |
|---|---|
| full render 1080p / 64 spp | 15 s |
| add-on path (540p / 2 spp + net) | **4.6 s** |

That is a 3.3x speedup. The gain grows on heavier scenes, where sample count
dominates the render time instead of EEVEE's fixed overhead.

## Known limitations

- **Not real-time.** Each frame needs a full render; the viewport does not
  expose the G-buffer.
- **Half resolution only.** The network is trained for exactly 2x.
- **Output is softer than a full render.** It removes noise but does not add
  detail the input never had.
- **Flicker.** Generated detail varies slightly between frames; static areas
  may shimmer compared to a clean render.

## Troubleshooting

**"Python with torch not found"** — set the Python path in the preferences to
`.venv/Scripts/python.exe` inside this repository.

**"No module named model_lr"** — set the repository folder to the root of this
repository (the one with `src/` inside).

**Black or pink result** — the depth pass may be empty; check that the scene
camera has geometry in front of it and that the render engine is EEVEE or
Cycles.
