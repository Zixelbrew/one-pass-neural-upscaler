"""Tiled inference in BATCHES (tiles stacked, not one at a time).

Sequential tiling starved the GPU; this fills it. Cost model: same pixels
plus halo overhead, so it can approach full-frame speed but not beat it.
Value is memory, not speed.
"""
import sys, os, time
import torch
import torch.nn.functional as F
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import Net
from tile_infer import infer_full, psnr

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def infer_tiled_batched(net, x, tile=256, halo=64, bt=8):
    B, C, H, W = x.shape
    xi = net.compute_xi(x)
    out = torch.zeros(B, 3, H, W, dtype=x.dtype, device=x.device)
    coords = [(y0, x0) for y0 in range(0, H, tile) for x0 in range(0, W, tile)]
    T = tile + 2 * halo

    for i in range(0, len(coords), bt):
        chunk = coords[i:i + bt]
        subs, meta = [], []
        for (y0, x0) in chunk:
            y1, x1 = min(y0 + tile, H), min(x0 + tile, W)
            ys, xs = max(0, y0 - halo), max(0, x0 - halo)
            ye, xe = min(H, y1 + halo), min(W, x1 + halo)
            s = x[:, :, ys:ye, xs:xe]
            s = F.pad(s, (0, T - (xe - xs), 0, T - (ye - ys)))
            subs.append(s)
            meta.append((y0, y1, x0, x1, ys, xs))
        batch = torch.cat(subs, 0)
        xi_b = xi.expand(len(chunk), -1)
        with torch.no_grad():
            p, _ = net(batch, xi_b)
        for j, (y0, y1, x0, x1, ys, xs) in enumerate(meta):
            out[:, :, y0:y1, x0:x1] = p[j:j + 1, :, y0 - ys:y0 - ys + (y1 - y0),
                                                    x0 - xs:x0 - xs + (x1 - x0)]
    return out


def bench(fn, n=4, warm=2):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record(); fn(); e1.record(); torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1))
    return float(np.median(ts))


def main():
    dev = "cuda"
    ck = torch.load(os.path.join(REPO, "checkpoints", "run2_last.pt"), map_location=dev)
    net = Net().to(dev).half().eval()
    net.load_state_dict({k: v.half() for k, v in ck["net"].items()})
    torch.backends.cudnn.benchmark = True

    for (W, H) in [(1920, 1080), (3840, 2160)]:
        x = torch.rand(1, 15, H, W, device=dev).half()
        print(f"\n=== {W}x{H} ===", flush=True)
        torch.cuda.reset_peak_memory_stats()
        try:
            ref = infer_full(net, x); torch.cuda.synchronize()
            t_full = bench(lambda: infer_full(net, x))
            vram = torch.cuda.max_memory_allocated() / 1024 ** 2
            print(f"  full          : {t_full:7.2f} ms   vram {vram:6.0f} MB", flush=True)
        except torch.cuda.OutOfMemoryError:
            print("  full          : OOM", flush=True)
            torch.cuda.empty_cache(); ref = None; t_full = None

        for tile, halo, bt in ((512, 64, 4), (256, 64, 8), (256, 64, 16)):
            try:
                torch.cuda.reset_peak_memory_stats()
                t0 = time.time()
                out = infer_tiled_batched(net, x, tile=tile, halo=halo, bt=bt)
                torch.cuda.synchronize()
                d = psnr(out, ref) if ref is not None else None
                vram = torch.cuda.max_memory_allocated() / 1024 ** 2
                del out; torch.cuda.empty_cache()
                t = bench(lambda: infer_tiled_batched(net, x, tile=tile, halo=halo, bt=bt), n=3)
                sp = f"{t_full/t:5.2f}x" if t_full else "   - "
                dp = f"{d:6.2f} dB" if d is not None else "   -   "
                print(f"  tile {tile:4d} h{halo} b{bt:2d}: {t:7.2f} ms  speedup {sp}  "
                      f"vs full {dp}  vram {vram:6.0f} MB  ({time.time()-t0:.1f}s)", flush=True)
            except torch.cuda.OutOfMemoryError:
                print(f"  tile {tile} h{halo} b{bt}: OOM", flush=True)
                torch.cuda.empty_cache()

    print("\ndone", flush=True)


if __name__ == "__main__":
    main()
