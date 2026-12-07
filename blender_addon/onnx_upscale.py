"""ONNX inference for the upscaler, numpy only.

This runs inside Blender's own Python (3.13) using the bundled onnxruntime
wheel, so the add-on needs no external Python, no PyTorch and no venv.

The preprocessing mirrors src/dataset_lr.build_frame_input_lr exactly: the
network was trained on that exact layout, so any deviation shows up as a
visible quality drop.
"""
import numpy as np

NEAR, FAR = 0.1, 100.0
LOG_NEAR = np.log(NEAR)
LOG_SPAN = np.log(FAR) - LOG_NEAR


def tonemap(x):
    return (1.0 - np.exp(-np.maximum(x, 0.0))).astype(np.float32)


def depth_to_norm(d):
    d = np.where(d > 1e5, 0.0, d).astype(np.float32)
    valid = (d > 0).astype(np.float32)
    d = np.clip(d, NEAR, FAR)
    n = 1.0 - (np.log(d) - LOG_NEAR) / LOG_SPAN
    return np.clip(n, 0, 1) * valid, valid


def normals_view(nw, cam_mat):
    """Rotate normals from world to view space, exactly like training."""
    R = np.array(cam_mat, dtype=np.float32)[:3, :3]
    h, w, _ = nw.shape
    return (nw.reshape(-1, 3) @ R).reshape(h, w, 3).astype(np.float32)


def half(a):
    """(H,W,C) -> (H/2,W/2,C) by 2x2 area average (what torch 'area' does)."""
    h, w = a.shape[0] // 2 * 2, a.shape[1] // 2 * 2
    a = a[:h, :w].astype(np.float32)
    return a.reshape(h // 2, 2, w // 2, 2, -1).mean(axis=(1, 3))


def build_input(img, depth, normal, albedo, mv, cam_mat,
                jx=0.0, jy=0.0, already_lr=True):
    """Assemble the 15-channel LR conditioning.

    img/depth/normal/albedo are full-resolution pass buffers; mv is in full-res
    pixels. Returns a (1,15,h,w) float32 array ready for the network.
    """
    img = tonemap(np.asarray(img, dtype=np.float32))[..., :3]
    H, W = img.shape[:2]
    # In the add-on the EXR is rendered at the low resolution already, so the
    # passes are LR and must not be halved again. When already_lr is False the
    # buffers are full resolution and get area-averaged, like at training time.
    h, w = (H, W) if already_lr else (H // 2, W // 2)

    lr = img
    if abs(jx) > 1e-6 or abs(jy) > 1e-6:
        # shift by the sub-pixel jitter, in LR pixels
        sx, sy = int(round(-jx * w / W)), int(round(-jy * h / H))
        lr = np.roll(lr, (sy, sx), axis=(0, 1))

    dn, valid_d = depth_to_norm(np.asarray(depth, dtype=np.float32))
    nv = normals_view(np.asarray(normal, dtype=np.float32), cam_mat)
    alb = np.clip(np.asarray(albedo, dtype=np.float32)[..., :3], 0, 1)
    mv = np.asarray(mv, dtype=np.float32)

    mag = np.sqrt((mv ** 2).sum(-1))
    valid_mv = ((mag < 0.5 * H) & (valid_d > 0)).astype(np.float32)

    if already_lr:
        lr_h, dn_lr = lr, dn[..., None]
        nv_lr, alb_lr, mv_lr = nv, alb, mv
        val_lr = valid_mv[..., None]
    else:
        lr_h = half(lr)
        dn_lr = half(dn[..., None])
        nv_lr = half(nv)
        alb_lr = half(alb)
        mv_lr = half(mv) / 2.0
        val_lr = half(valid_mv[..., None])

    jit = np.zeros((lr_h.shape[0], lr_h.shape[1], 2), np.float32)
    jit[..., 0] = jx / W
    jit[..., 1] = jy / H

    x = np.concatenate([lr_h, dn_lr, nv_lr, alb_lr, mv_lr, val_lr, jit], axis=-1)
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None]).astype(np.float32)


class Upscaler:
    def __init__(self, model_path):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(model_path, opts,
                                         providers=["CPUExecutionProvider"])
        self.name = self.sess.get_inputs()[0].name

    def __call__(self, x):
        y = self.sess.run(None, {self.name: x})[0]
        return np.clip(y[0].transpose(1, 2, 0), 0, 1)
