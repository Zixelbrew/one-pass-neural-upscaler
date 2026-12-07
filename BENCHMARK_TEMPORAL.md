# Temporal benchmark: real user scene (Minecraft, 20 consecutive frames)

Purpose: measure whether temporal EMA on the shared latent reduces flicker on a
scene the model was NOT trained on. This is the honest test for the idea.

Scene: scenes/user_scene_fixed.blend (user-provided, not redistributed)
Frames: 1..20 consecutive, 1920x1080 ground truth, 960x540 / 2 spp input
Date: 2026-12-06

Baseline (LR model, no temporal state, lr_last.pt):

| metric   | model  | bicubic |
|----------|--------|---------|
| PSNR     | 29.37  | 24.92   |
| SSIM     | 0.9147 | 0.8351  |
| LPIPS    | 0.0546 | 0.1588  |
| temporal | 0.0103 | 0.0094  |
| flicker  | 0.0043 | 0.0038  |

Reading: the model wins on accuracy by a wide margin (+4.45 dB, LPIPS 2.9x) but
loses on temporal stability by ~10%. It removes noise but introduces slight
frame-to-frame variation in generated detail, because it has no state across
frames.

What temporal EMA should change: update the latent between frames
    xi_t = alpha * xi_{t-1} + (1 - alpha) * enc(frame_t)
so the generator receives a slowly-varying scene description. If it works,
flicker and temporal should drop below the bicubic baseline without adding
ghosting (there is no pixel history to ghost).

Success criterion: temporal <= 0.0094 (bicubic) and flicker <= 0.0038 while
keeping PSNR >= 29.0.

Commands:
  blender -b scenes/user_scene_fixed.blend --python tools/render_user_scene.py -- \
      --out data/user/clip_seq --frames 1,...,20 --res 1920x1080
  python src/eval.py --arch lr --ckpt <ckpt> --data data/user --val-clips 0 --max-frames 20
