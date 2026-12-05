"""Compact tiling benchmark with progress logging."""
import sys, os, time
import torch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import Net
from tile_infer import infer_full, infer_tiled, psnr

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def bench(fn, x, n=5, warm=2):
    for _ in range(warm):
        fn(x)
    torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record(); fn(x); e1.record(); torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1))
    return float(np.median(ts))


def main():
    dev = "cuda"
    ck = torch.load(os.path.join(REPO, "checkpoints", "run2_last.pt"), map_location=dev)
    net = Net().to(dev).half().eval()
    net.load_state_dict({k: v.half() for k, v in ck["net"].items()})
    torch.backends.cudnn.benchmark = True

    for (W, H) in [(1920, 1080)]:
        x = torch.rand(1, 15, H, W, device=dev).half()
        print(f"== {W}x{H} ==", flush=True)
        ref = infer_full(net, x); torch.cuda.synchronize()
        t_full = bench(lambda z: infer_full(net, z), x)
        print(f"  full          {t_full:7.1f} ms", flush=True)

        for tile, halo in ((512, 32), (256, 32), (128, 32)):
            t0 = time.time()
            out = infer_tiled(net, x, tile=tile, halo=halo)
            d = psnr(out, ref)
            t = bench(lambda z, tl=tile, hl=halo: infer_tiled(net, z, tile=tl, halo=hl), x, n=3)
            print(f"  tile {tile:4d}/h{halo}  {t:7.1f} ms  {t_full/t:5.2f}x  "
                  f"vs full {d:6.3f} dB  ({time.time()-t0:.0f}s)", flush=True)
            torch.cuda.empty_cache()


main()
