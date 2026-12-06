"""Export the LR upscaler to ONNX and verify numerical parity.

The exported graph takes the 15-channel low-resolution conditioning and returns
RGB at 2x. Dynamic axes on H/W so one file serves any resolution.

Usage:
  python src/export_onnx.py --ckpt checkpoints/lr_last.pt --out lr_upscaler.onnx
  python src/export_onnx.py --ckpt checkpoints/lr_last.pt --check
"""
import os
import sys
import argparse
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_lr import NetLR

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class ExportWrapper(torch.nn.Module):
    """Fixed 2x scale, no xi output — knobs a runtime does not need."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        y, _ = self.net(x)
        return y


def load_net(ckpt, dev):
    ck = torch.load(ckpt, map_location=dev)
    use_xi = any(k.startswith("xi_enc") for k in ck["net"])
    net = NetLR(use_xi=use_xi).to(dev).float().eval()
    net.load_state_dict(ck["net"])
    return net, use_xi, ck.get("step")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(REPO, "checkpoints", "lr_last.pt"))
    ap.add_argument("--out", default=os.path.join(REPO, "lr_upscaler.onnx"))
    ap.add_argument("--check", action="store_true", help="verify parity with onnxruntime")
    args = ap.parse_args()

    net, use_xi, step = load_net(args.ckpt, "cpu")
    print(f"loaded {args.ckpt} step={step} use_xi={use_xi}")

    wrapper = ExportWrapper(net).eval()
    dummy = torch.rand(1, 15, 180, 320)

    with torch.no_grad():
        ref = wrapper(dummy)

    torch.onnx.export(
        wrapper, dummy, args.out,
        input_names=["cond"], output_names=["rgb"],
        dynamic_axes={"cond": {0: "batch", 2: "h", 3: "w"},
                      "rgb": {0: "batch", 2: "h2", 3: "w2"}},
        opset_version=17,
        do_constant_folding=True,
        dynamo=True,
    )
    # merge external weights into a single self-contained file
    import onnx
    m = onnx.load(args.out)
    onnx.save_model(m, args.out, save_as_external_data=False)
    data_side = args.out + ".data"
    if os.path.exists(data_side):
        os.remove(data_side)
    size = os.path.getsize(args.out) / 1024**2
    print(f"wrote {args.out} ({size:.1f} MB, self-contained)")

    if args.check:
        import onnxruntime as ort
        sess = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"])
        inp = sess.get_inputs()[0]
        out = sess.run(None, {inp.name: dummy.numpy()})[0]
        diff = np.abs(out - ref.numpy()).max()
        rel = diff / (np.abs(ref.numpy()).max() + 1e-8)
        print(f"max abs diff vs torch: {diff:.6f} (relative {rel:.2e})")
        print("shape:", out.shape, "expected:", tuple(ref.shape))
        # dynamic resolution check
        d2 = torch.rand(1, 15, 270, 480)
        with torch.no_grad():
            r2 = wrapper(d2)
        o2 = sess.run(None, {inp.name: d2.numpy()})[0]
        print("dynamic res 480x270 ->", o2.shape, "expected", tuple(r2.shape))


if __name__ == "__main__":
    main()
