"""Low-resolution-path upscaler (LR variant).

The difference from model.py: the U-Net runs entirely in *low* resolution and
the upscale to full resolution happens once, at the very end, as a pixel
shuffle. This cuts the pixel count inside the network by 4x (2x per axis) and
therefore AR/VRAM by roughly the same factor.

Input : 15 channels at (H/2, W/2)
        lr, inv-depth, view-normals, albedo, mv (in LR px), valid, jitter
Cond  : xi = global latent, computed from the LR view (even cheaper than before)
Output: RGB at (H, W), as a residual over the bicubic upscale of lr.

Deterministic: one forward pass, no sampling.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import ConvBlock, FiLM, XiEncoder, count_params


class NetLR(nn.Module):
    def __init__(self, cin=15, base=48, xi_dim=64, use_xi=True, scale=2):
        super().__init__()
        self.use_xi = use_xi
        self.scale = scale
        c = [base, base * 2, base * 3, base * 4]
        self.xi_enc = XiEncoder(cin, xi_dim) if use_xi else None
        self.e0 = ConvBlock(cin, c[0])
        self.e1 = ConvBlock(c[0], c[1])
        self.e2 = ConvBlock(c[1], c[2])
        self.e3 = ConvBlock(c[2], c[3])
        self.mid = ConvBlock(c[3], c[3])
        self.d3 = ConvBlock(c[3] + c[3], c[2])
        self.d2 = ConvBlock(c[2] + c[2], c[1])
        self.d1 = ConvBlock(c[1] + c[1], c[0])
        self.d0 = ConvBlock(c[0] + c[0], c[0])
        if use_xi:
            self.f0 = FiLM(xi_dim, c[0])
            self.f1 = FiLM(xi_dim, c[1])
            self.f2 = FiLM(xi_dim, c[2])
            self.f3 = FiLM(xi_dim, c[3])
            self.fm = FiLM(xi_dim, c[3])
        # one conv straight to scale^2 * 3 channels, then a memory shuffle
        self.head = nn.Conv2d(c[0], 3 * scale * scale, 3, padding=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def compute_xi(self, x):
        if not self.use_xi:
            return None
        return self.xi_enc(F.interpolate(x, scale_factor=0.5, mode="area"))

    def forward(self, x, xi=None):
        """x: (N,15,H/2,W/2) low-res conditioning -> (N,3,H,W), xi."""
        if self.use_xi and xi is None:
            xi = self.compute_xi(x)

        def film(mod_name, h):
            if not self.use_xi:
                return h
            return getattr(self, mod_name)(h, xi)

        e0 = film("f0", self.e0(x))
        e1 = film("f1", self.e1(F.avg_pool2d(e0, 2)))
        e2 = film("f2", self.e2(F.avg_pool2d(e1, 2)))
        e3 = film("f3", self.e3(F.avg_pool2d(e2, 2)))
        m = film("fm", self.mid(e3))

        d3 = self.d3(torch.cat([F.interpolate(m, size=e3.shape[-2:], mode="nearest"), e3], 1))
        d2 = self.d2(torch.cat([F.interpolate(d3, size=e2.shape[-2:], mode="nearest"), e2], 1))
        d1 = self.d1(torch.cat([F.interpolate(d2, size=e1.shape[-2:], mode="nearest"), e1], 1))
        d0 = self.d0(torch.cat([F.interpolate(d1, size=e0.shape[-2:], mode="nearest"), e0], 1))

        res = F.pixel_shuffle(self.head(d0), self.scale)          # (N,3,H,W)
        base = F.interpolate(x[:, :3], scale_factor=self.scale,
                             mode="bicubic", align_corners=False)
        return torch.clamp(base + res, 0, 1), xi


if __name__ == "__main__":
    import torch.cuda as cu
    net = NetLR().cuda()
    print("params:", round(count_params(net) / 1e6, 3), "M")
    x = torch.rand(1, 15, 540, 960, device="cuda")   # LR side of 1080p
    net.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        y, xi = net(x)
    cu.synchronize()
    print("out", tuple(y.shape), y.dtype, "xi", tuple(xi.shape))
    print("vram 1080p MB:", round(cu.max_memory_allocated() / 1024**2))
