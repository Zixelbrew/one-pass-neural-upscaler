"""Tiled inference: xi computed once on the full frame, tiles with halo."""
import sys, os, time
import torch
import torch.nn.functional as F
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import Net

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def infer_full(net, x):
    with torch.no_grad():
        p, _ = net(x)
    return p


def infer_tiled(net, x, tile=256, halo=32):
    B, C, H, W = x.shape
    xi = net.compute_xi(x)
    out = torch.zeros(B, 3, H, W, dtype=x.dtype, device=x.device)
    for y0 in range(0, H, tile):
        for x0 in range(0, W, tile):
            y1, x1 = min(y0 + tile, H), min(x0 + tile, W)
            ys, xs = max(0, y0 - halo), max(0, x0 - halo)
            ye, xe = min(H, y1 + halo), min(W, x1 + halo)
            sub = x[:, :, ys:ye, xs:xe]
            with torch.no_grad():
                p, _ = net(sub, xi)
            out[:, :, y0:y1, x0:x1] = p[:, :, y0 - ys:y1 - ys, x0 - xs:x1 - xs]
    return out


def bench(fn, x, n=15, warm=3):
    for _ in range(warm):
        fn(x)
    torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record(); fn(x); e1.record(); torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1))
    return float(np.median(ts))


def psnr(a, b):
    mse = ((a - b) ** 2).mean().item()
    return 10 * np.log10(1.0 / max(mse, 1e-10))


def main():
    dev = "cuda"
    ck = torch.load(os.path.join(REPO, "checkpoints", "run2_last.pt"), map_location=dev)
    net = Net().to(dev).half().eval()
    net.load_state_dict({k: v.half() for k, v in ck["net"].items()})
    torch.backends.cudnn.benchmark = True

    for (W, H) in [(1920, 1080), (3840, 2160)]:
        x = torch.rand(1, 15, H, W, device=dev).half()
        try:
            ref = infer_full(net, x)
            torch.cuda.synchronize()
            t_full = bench(lambda z: infer_full(net, z), x)
            print(f"\n{W}x{H}  full: {t_full:7.2f} ms  vram {torch.cuda.max_memory_allocated()/1024**2:6.0f} MB")
        except torch.cuda.OutOfMemoryError:
            print(f"\n{W}x{H}  full: OOM")
            torch.cuda.empty_cache(); ref = None; t_full = None

        for tile in (512, 256, 128):
            try:
                out = infer_tiled(net, x, tile=tile)
                d = psnr(out, ref) if ref is not None else None
                t = bench(lambda z, tl=tile: infer_tiled(net, z, tile=tl), x, n=8)
                sp = f"{t_full/t:5.2f}x" if t_full else "   -"
                dp = f"{d:6.3f} dB" if d is not None else "   -  "
                print(f"  tile {tile:4d}: {t:7.2f} ms  speedup {sp}  vs full {dp}")
                torch.cuda.empty_cache()
            except torch.cuda.OutOfMemoryError:
                print(f"  tile {tile:4d}: OOM")
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
