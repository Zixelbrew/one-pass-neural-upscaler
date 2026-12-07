# One-pass neural upscaler with G-buffer

A small, deterministic, **single-forward-pass** network that turns a cheap noisy
low-resolution frame plus G-buffer data into a clean, temporally stable
full-resolution frame. Trained end-to-end on a consumer **RTX 3060 (12 GB)** in
one night.

![Comparison](samples/compare_sheet.png)

*Each row: model · bicubic upscale of the same noisy input · ground truth.
Input is 320×180 at 2 samples/pixel with per-frame sub-pixel jitter.*

## Quickstart

**Blender users** (the intended way):

1. Download `neural_upscale.zip` from [Releases](../../releases) and the
   checkpoint `v03_final.pt`.
2. `Edit > Preferences > Add-ons > Install from Disk` → pick the zip → enable it.
3. In the add-on preferences set the checkpoint path and the path to this
   repo's `.venv/Scripts/python.exe`.
4. `Properties > Render > Neural Upscale` → **Fast Render**.

**Python users**:

```bash
python -m venv .venv && .venv/Scripts/pip install -r requirements.txt
.venv/Scripts/python src/eval.py --arch lr --ckpt checkpoints/v03_final.pt --latency
```

Both need the checkpoint, which is not in the repo (35 MB, released separately).

> **This is not a DLSS killer.** It will not beat DLSS/FSR/XeSS on quality or
> speed, and it is not meant to. It is an open, modular brick: a reproducible
> recipe — data generator, model, losses, metrics — that people with more
> compute can scale up, distill and integrate into engines.

## What it does

```
  noisy LR frame (half resolution, 2 spp, per-frame jitter)
  + depth + view-normals + albedo + motion vectors
                    │
                    ▼
        [ 15-channel input ] ──► U-Net (2.9M params) ──► clean 2x frame
                                             │
                                             └─ residual over bicubic
```

- **One pass.** No diffusion, no iteration: latency is flat and predictable.
- **Deterministic.** Same input → bit-identical output.
- **Runs in low resolution.** The network processes the LR frame and upsamples
  once at the end with `pixel_shuffle`. That is 55 ms at 1080p and 467 MB of
  VRAM on an RTX 3060, against 310 ms and 8.9 GB for the same model working at
  full resolution.
- **Temporally stable by loss**, not by recurrence: training penalises warped
  disagreement between consecutive predictions, with a separate term for
  static regions.

### About the shared latent

The project started with a different bet: that a small global latent ξ, taken
from a coarse view of the frame and injected through FiLM, would help per-pixel
decisions. **It did not.** Four ablations (HR denoising, tiling, LR path, EMA)
all came out within noise of the model without it, and on the real scene the
no-ξ model was 0.58 dB better. The final model does not use ξ; the code is kept
because the idea may still pay off for frame generation or render budgeting,
where a global signal is the right shape of information. Details in
[the negative-results section](#the-shared-latent-does-not-help-four-negative-results).

## Current model (v0.3): longer training on the PBR set, and what it revealed

v0.3 is v0.2 trained 14,000 steps longer. The interesting part is not the
number, it is the split:

| | v0.2 | **v0.3** |
|---|---|---|
| PBR validation | 32.59 | **33.64** |
| Minecraft-style scene (independent) | 32.11 | 32.14 |

**+1.0 dB where the model is trained, +0.03 dB where it is not.** The model
learned the Poly Haven collection, not how to restore detail in general. That
is overfitting to the domain, and a single same-domain validation would have
hidden it.

Both versions are released. v0.3 is the better default for typical Blender
scenes, which use PBR textures. v0.2 is safer for stylised or low-poly art.

Everything below describes the v0.2 dataset change, which is what produced the
original jump from 29.95 to 32.11.

Procedural materials (noise, voronoi, checker) have no high-frequency detail to
restore, so the network learned to smooth. The v0.2 dataset renders in **Cycles**
with **real CC0 PBR textures** from Poly Haven — 40 clips, 512×288, 16 spp,
diffuse + normal + roughness maps.

On a real user scene (19k triangles, 2303 objects, 20 frames, 1080p):

| | v0.1 | **v0.2** | bicubic |
|---|---|---|---|
| PSNR ↑ | 29.95 | **32.11** | 25.52 |
| SSIM ↑ | 0.927 | **0.948** | 0.853 |
| LPIPS ↓ | 0.054 | **0.053** | 0.160 |
| temporal ↓ | 0.0099 | **0.0062** | 0.0051 |

**+2.2 dB over v0.1, +6.6 dB over bicubic.** Same architecture, same parameter
count — only the data changed. This is the strongest evidence in the repo that
the bottleneck was the dataset, not the model.

## Results (v0.1, procedural data)

Six held-out clips (never seen in training), 48 frames each, 640×360 output.
Baseline is bicubic upscaling of the same noisy input — i.e. what you get for
free.

| metric | bicubic | **this model** | gain |
|---|---|---|---|
| PSNR ↑ | 31.50 | **38.05** | +6.54 dB |
| SSIM ↑ | 0.868 | **0.956** | +0.088 |
| LPIPS ↓ | 0.185 | **0.033** | 5.6× better |
| temporal error ↓ | 0.0371 | **0.0324** | −13% |
| static flicker ↓ | 0.0278 | **0.0217** | −22% |

The gain is large because the input is genuinely bad: a quarter of the pixel
count at two samples per pixel. This is not comparable to production upscalers,
whose inputs are of incomparably higher quality.

Video (model | bicubic | ground truth): [`samples/compare.mp4`](samples/compare.mp4)

### Scene complexity

The model was then fine-tuned on a second, harder domain: 60 more clips with
30–60 objects, SIMPLE subdivision to tens of thousands of polygons, displace
modifiers for surface relief, 3–7 lights and ray-traced shading. Both domains
were kept in training (50/50) so the model would not forget the easy one.

| metric | simple, bicubic | simple, model | complex, bicubic | complex, model |
|---|---|---|---|---|
| PSNR ↑ | 31.50 | **38.05** | 27.32 | **33.49** |
| SSIM ↑ | 0.868 | **0.956** | 0.852 | **0.953** |
| LPIPS ↓ | 0.185 | **0.033** | 0.210 | **0.039** |
| temporal error ↓ | 0.0371 | **0.0324** | 0.0452 | **0.0346** |
| static flicker ↓ | 0.0278 | **0.0217** | 0.0371 | **0.0204** |

Gain over bicubic: **+6.5 dB / 5.6× LPIPS** on simple scenes, **+6.2 dB /
5.4× LPIPS** on complex ones. Fine-tuning did not trade one domain for the
other — simple-scene PSNR went *up* from 37.62 to 38.05.

What complex scenes cost: validation PSNR plateaus at ~33 dB and does not move
past ~10k steps. That ceiling is a data problem, not an architecture one —
60 synthetic clips with one style of geometry is not enough variety for the
model to generalise further. The obvious next step is 200–300 clips including
alpha-tested foliage, real UV textures and varied interiors.

### Latency and VRAM

RTX 3060, FP16, batch 1, CUDA events, 60 iterations after warmup:

| output resolution | median | p95 | VRAM |
|---|---|---|---|
| 640×360 | 20.0 ms | 21.3 ms | 218 MB |
| 1280×720 | 77.2 ms | 83.4 ms | 722 MB |
| 1920×1080 | 164.5 ms | 174.1 ms | 1,567 MB |

**Not real time at 1080p on this GPU** — 7 fps. Most of the time is spent at
full resolution, where the model is memory-bound rather than compute-bound.

## Blender add-on

`blender_addon/` — a panel in `Properties > Render` with two buttons: one frame,
or the whole animation. It renders at half resolution with 2 samples, grabs the
G-buffer passes, runs the network and writes the upscaled PNG.

Measured on a Minecraft-style scene (2303 objects, 1080p):

| | time |
|---|---|
| full render, 64 spp | 15.0 s |
| add-on path, 2 spp + network | **4.6 s** |

Install: see [blender_addon/README.md](blender_addon/README.md). The add-on needs
Python with PyTorch, so it calls this repo's `.venv` — Blender's own Python has
no torch.

## Reproducing the pipeline

Everything below rebuilds the model from scratch. You do not need it to use the
add-on.

```bash
# 1. environment (Python 3.12)
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt

# 2. generate data (resumable; ~16 min on a 3060, 24 GB)
blender.exe -b --factory-startup --python tools/gen_dataset.py -- \
    --out data/train --clips 60 --frames 48 --res 640x360 --seed 7

# 3. train (~3.5 h on a 3060)
python src/train.py --tag run --steps 30000 --batch 8 --crop 256 --workers 4

# 4. evaluate (quality + latency + VRAM)
python src/eval.py --ckpt checkpoints/run_last.pt --latency

# 5. comparison video
python src/make_video.py checkpoints/run_last.pt
```

The current model is `checkpoints/v03_final.pt` (2.9M parameters, LR path, no ξ,
trained on the Cycles/PBR dataset).
Other checkpoints are ablations kept for the write-ups below.

## Repository layout

```
tools/gen_dataset.py      Blender 5.3 generator: scenes, passes, EXR -> npz
tools/monitor_thermal.py  GPU/CPU watchdog (temps, clocks, throttling)
src/model.py              U-Net + ξ encoder + FiLM
src/dataset.py            pairs of frames, view-space normals, jitter compensation
src/train.py              Charbonnier + LPIPS + temporal + flicker + ξ terms
src/eval.py               PSNR/SSIM/LPIPS/temporal/flicker, latency, VRAM
src/make_video.py         side-by-side comparison render
src/preview.py            quick visual sanity check of a generated frame
PROGRESS.md               engineering log: what broke, why, and the fixes
```

## Dataset

Generated procedurally in Blender 5.3 (EEVEE); no external assets required.

Per clip: randomized scene — 16–34 primitives with procedural noise/Voronoi/
checker/wave textures, 1–3 area lights, a camera moving along an arc, ~35% of
objects animated.

Per frame:

| file | contents |
|---|---|
| `fXXXX_gbuf.npz` | `gt` (clean, 32 spp), `depth` (m), `normal` (world-space), `albedo`, `mv` (pixels), `cam_mat` |
| `fXXXX_lr.npz` | `lr` (half-res, 2 spp, sub-pixel jitter), `jitter` (pixels) |

### Motion-vector convention (verified empirically)

`sample(frame_t, x - mv) ≈ frame_{t-1}`.

Vectors are in **full-resolution pixels**, not normalised UV. They are available
with motion blur disabled. Warping a frame by its own vectors drops the mean
error from 0.023 to 0.0058.

### Dynamic range

The renderer produces linear radiance (highlights up to ~7.0) while the network
head clamps to [0, 1]. Without tone compression, ~10% of pixels are unreachable
and training diverges. The pipeline applies `1 - exp(-x)` at load time.

## Limitations

- **Synthetic domain.** Blender's buffers are ideal: exact motion vectors,
  linear depth, world-space normals. A real engine provides motion vectors in UV
  space, reversed non-linear depth and quantised normals; the model degrades on
  such data without fine-tuning.
- **Scene complexity gap.** Training scenes are 16–34 low-polygon primitives
  with procedural textures and 1–3 lights. Dense geometry, packed UV layouts,
  filtered texture artifacts and many shadow-casting lights are outside the
  training distribution.
- **No history buffer.** Frames are processed independently, so information
  hidden in previous frames is never accumulated.
- **Not real time at 1080p** on a 3060.
- **Albedo is only valid for dielectrics** (metallic forced to 0 in the
  generator).
- **In-distribution evaluation only** — no cross-domain test was run.


## The shared latent does not help: four negative results

The project started from the idea that a compact "shared state" xi - 64 numbers
encoding the whole frame - could coordinate per-pixel decisions the way Jeveration
does for generation. Four experiments later, it does not.

| where it was tested | what was tried | outcome |
|---|---|---|
| HR denoiser | xi + FiLM vs none | 37.62 vs 37.68 PSNR - no gain |
| tile seams | one shared xi for all tiles | seams unchanged, PSNR -0.4 dB |
| LR upscaler | xi vs none, 30k steps each | 31.52 vs 31.51 - no gain |
| temporal EMA xi | state carried across frames, 12k steps | temporal 0.0097 (best) but LPIPS 0.0699 (worst) |

Full evaluation on the 20-frame Minecraft benchmark (a scene the model never saw):

| model | PSNR | SSIM | LPIPS | temporal | flicker |
|---|---|---|---|---|---|
| with xi | 29.37 | 0.9147 | 0.0546 | 0.0103 | 0.0043 |
| **without xi** | **29.95** | **0.9268** | **0.0543** | 0.0099 | 0.0041 |
| temporal EMA | 29.52 | 0.9162 | 0.0699 | **0.0097** | 0.0042 |
| bicubic | 24.92 | 0.8351 | 0.1588 | **0.0094** | **0.0038** |

**The final model is the one without the shared latent.** It is smaller
(2.9M vs 3.05M parameters), better on the real scene by 0.58 dB, and simpler.

Why the idea failed here: in generation there are many valid answers and they
must be coordinated - that is what the shared state is for. In restoration there
is one answer, the loss pins every pixel to it, and nothing needs coordinating.
The EMA variant did reduce temporal error slightly, but at the cost of accuracy:
stability bought with blur is not stability.

The mechanism stays in the codebase (`--no-xi` disables it) for the settings
where it may still matter: adversarial upscaling, frame generation, and stereo.

## Ablation: does the shared latent ξ actually help?

We trained the same architecture with the shared latent **removed** (no ξ encoder,
no FiLM — 2.013M params vs 2.146M), on identical data, identical schedule, 30,000
steps each. Evaluated on 288 frames from 6 held-out clips (full frames, not crops).

| | with ξ | without ξ | delta |
|---|---|---|---|
| PSNR ↑ | 37.62 | **37.68** | +0.06 for **without** |
| SSIM ↑ | 0.9550 | **0.9554** | +0.0004 |
| LPIPS ↓ | **0.0356** | 0.0359 | +0.0003 |
| temporal error ↓ | 0.0323 | **0.0318** | −0.0005 |
| static flicker ↓ | 0.0221 | **0.0217** | −0.0004 |

**Conclusion: in a restoration task, the shared latent does not help.** The model
without it is marginally better on PSNR, temporal error and flicker, and
marginally worse on LPIPS. All differences are inside measurement noise.

Why this is expected: in generation, many valid answers exist and parallel
per-position decisions must be coordinated, which is what ξ is for. In
restoration there is exactly one correct answer and the supervised loss already
pins every pixel to it — there is nothing to coordinate.

The mechanism is kept in the codebase for the settings where it *should* matter:
generative (adversarial) upscaling, frame generation, and a temporal variant of
the state (`ξ_t = 0.9·ξ_{t-1} + 0.1·enc(frame_t)`) that could give temporal
stability without a pixel history buffer. See "next steps".

**Methodology note:** an earlier internal estimate suggested ξ gave ~0.6 dB. That
number came from the in-training validation loop, which evaluates only 8 frames
and is therefore dominated by noise. The table above uses the full evaluation
script over 288 frames. The 8-frame loop has since been widened.


## LR-path architecture: 3x faster, 3.6x less VRAM, -0.5 dB

The original model runs at full resolution: bicubic upscales the noisy 320x180
frame to 640x360, and the U-Net cleans it there. That costs 8.9 GB of VRAM at
1080p and 179 ms per frame.

The LR variant (src/model_lr.py) runs the whole U-Net in low resolution and
upscales once at the end with a pixel shuffle. Same inputs, same losses, same
data (180 clips), 30k steps each.

| metric | HR (`ft3`) | LR | delta |
|---|---|---|---|
| PSNR | 32.01 | 31.52 | -0.49 dB |
| SSIM | 0.9473 | 0.9321 | -0.015 |
| LPIPS | 0.0459 | 0.0495 | +0.0036 |
| temporal | 0.0418 | **0.0393** | better |
| flicker | 0.0238 | **0.0220** | better |
| latency 640x360 | 21.5 ms | **7.2 ms** | 3.0x |
| latency 720p | 81.0 ms | **25.6 ms** | 3.2x |
| latency 1080p | 179 ms | **55 ms** | 3.2x |
| VRAM 1080p | 1702 MB | **467 MB** | 3.6x |

Parameters: 2.15M (HR) vs 3.05M (LR) - the LR net is wider because it can
afford to be; the pixel count still wins.

Trade-off: half a decibel of fidelity for three times the speed and a third of
the memory. Temporal stability improves rather than degrades, which is the
opposite of what one might expect from losing detail.

Data note: the LR path cannot use `data/train` directly at training speed -
numpy preprocessing dominates. `src/prep_lr_cache.py` precomputes the
conditioning once (37 GB for 180 clips) and `--cached` reads it back, taking
training from 1.1 to 5.8 it/s.


## Negative result: adversarial fine-tuning did not help on this dataset

Three attempts to add a PatchGAN discriminator to the LR generator, all starting
from the supervised checkpoint (31.52 dB):

| attempt | setting | outcome |
|---|---|---|
| 1 | w_adv=0.1, D=1.56M | D collapsed to 0.88, PSNR 28.91 |
| 2 | w_adv=0.02, lr 3e-5 | D collapsed to 0.71, PSNR 29.87 |
| 3 | w_adv=0.005, R1=10, D=6.96M | D held ~1.4-1.9, but quality still fell |

Full evaluation at the best checkpoint of attempt 3 (step 4000) versus
supervised:

| metric | supervised | GAN (4k) | GAN (11k) |
|---|---|---|---|
| PSNR | **31.52** | 31.02 | 30.59 |
| SSIM | **0.9321** | 0.9217 | 0.9141 |
| LPIPS | **0.0495** | 0.0545 | 0.0631 |
| temporal | **0.0393** | 0.0418 | 0.0429 |
| flicker | **0.0220** | 0.0244 | 0.0254 |

**The GAN loses on every metric, including LPIPS.** It is not producing
sharpness - it is producing artefacts that the perceptual metric scores worse.

Diagnosis: the dataset is procedural geometry with noise textures. There is no
real high-frequency detail for a generator to recover, so the adversarial term
only teaches it to fabricate structure that does not exist. PatchGAN expects
natural image statistics (grass, hair, skin, fabric) - textures that L1
smooths and a discriminator can distinguish. Our cubes and displaced planes
have no such statistics.

Conclusion: keep the supervised LR model as the product. Revisit adversarial
training only with a real-photo or real-video dataset. The trainer and the
discriminator are kept in the repo (src/train_gan.py, src/discriminator.py)
so the experiment is reproducible.


## ONNX export (universality, not speed)

`src/export_onnx.py` exports the LR model to a self-contained ONNX file
(12.5 MB fp32) with dynamic H/W:

| | |
|---|---|
| file | `lr_upscaler.onnx` (12.5 MB) |
| input | `cond` (B,15,H,W) float32 |
| output | `rgb` (B,3,2H,2W) float32 |
| parity vs PyTorch | max abs diff **4.4e-06** |
| dynamic sizes | 320x180 and 480x270 both verified |

Measured latency on this machine (RTX 3060):

| runtime | 640x360 | 1080p |
|---|---|---|
| PyTorch CUDA fp16 | **55 ms** | **55 ms** (1080p) |
| PyTorch CPU | 70 ms | — |
| onnxruntime CPU | 268 ms | 3606 ms |
| onnxruntime DirectML | — | 2947 ms (static graph only) |

Two findings worth recording:

1. **DirectML cannot run the dynamic-shape graph** - it fails on `Reshape`
   (pixel_shuffle). A static export per resolution works, but it is still
   30x slower than PyTorch on the same GPU, so DML is not a useful path here.
2. **onnxruntime-gpu would need CUDA 12 + cuDNN 9** and did not come up in
   this environment. TensorRT or a working ORT-GPU build is the realistic
   path to matching PyTorch speed outside it.

So ONNX is exported for **portability** (people on other stacks can load it),
not as a speed-up. The fast path on NVIDIA remains PyTorch fp16.

## Performance experiments

Measured on the RTX 3060 at 1080p (FP16, batch 1, median of 4-5 runs).

| attempt | result | verdict |
|---|---|---|
| FP32 → FP16 weights | 203 → 145 ms | **1.4× — keep** |
| Tiled, sequential (256, halo 32) | 254 ms | 0.60× — worse |
| Tiled, batched (256, halo 64, batch 8) | 332 ms | 0.46× — worse |
| Tiled at 4K (512, halo 64, batch 4) | 953 ms vs 607 full | 0.64× — worse |
| INT8 | not yet measured | — |

**Tiling does not make this faster.** The full frame already saturates the GPU
(8.9 GB VRAM at 1080p); tiles add halo work and launch overhead without freeing
anything. What tiling *does* buy is memory: 8.9 GB → 1.6 GB, which is the
difference between "runs at 4K" and "doesn't". Use it for memory, not speed.

`src/tile_infer.py` and `src/tile_bench_batched.py` contain the implementation
and the benchmark, if you want to reproduce or extend it. Note that tiled output
differs from full-frame output by ~34 dB (PSNR) because tile edges are padded
with zeros; reflect-padding would close most of that gap.

The real speed lever left is architectural: run the encoder at half resolution
and only the decoder at full. That removes work rather than reshuffling it.

## What is actually reusable

1. The **data generator** — sequences with exact G-buffer and motion vectors,
   cheap to produce.
2. The **recipe** — which inputs, which losses, what breaks and why.
3. **Honest numbers on weak hardware** — rarely published.

## Attribution

The shared-state idea is from *Jeveration* ([arXiv:2611.24738](https://arxiv.org/abs/2611.24738)).
U-Net, FiLM and LPIPS are established public methods. The G-buffer-conditioned
upscaling problem has been studied by NVIDIA, AMD and Intel. What is specific to
this repository is the implementation: the generator, the pipeline wiring, the
motion-vector calibration for Blender 5.3, the HDR finding, and the measurements.

## How this was made

Built by Alexander Istomin together with an AI coding assistant (Hermes), which
wrote most of the implementation. The direction, the architecture and loss
choices, the hardware and every measurement are his; all code was validated by
running it end to end. The numbers in this README come from that run, not from
the assistant's claims.

## License

MIT — see [LICENSE](LICENSE). Generated data is yours; no restrictions.
