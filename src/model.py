"""Compact one-pass conditioned upscaler.

Input : 15 channels (lr_up, inv-depth, view-normals, albedo, mv, valid, jitter)
Cond  : xi = global latent from a coarse view of the frame (the "shared state")
Output: RGB at full resolution, predicted as a residual over the bicubic input.

Deterministic: no dropout, no sampling. One forward pass per frame.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def gn(c):
    return nn.GroupNorm(min(8, c), c)


class ConvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.n1 = gn(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.n2 = gn(cout)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        x = self.act(self.n1(self.c1(x)))
        x = self.act(self.n2(self.c2(x)))
        return x


class FiLM(nn.Module):
    """gamma/beta from the shared state xi, applied per channel."""

    def __init__(self, xi_dim, channels):
        super().__init__()
        self.to_gb = nn.Linear(xi_dim, channels * 2)
        nn.init.zeros_(self.to_gb.weight)
        nn.init.zeros_(self.to_gb.bias)

    def forward(self, x, xi):
        gb = self.to_gb(xi)[:, :, None, None]
        g, b = gb.chunk(2, dim=1)
        return x * (1 + g) + b


class XiEncoder(nn.Module):
    """Global latent from a heavily downsampled view of the conditioning.

    Cheap on purpose: it only has to say "what kind of frame is this".
    """

    def __init__(self, cin=15, dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, 32, 3, stride=2, padding=1), nn.SiLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.SiLU(inplace=True),
            nn.Conv2d(64, dim, 3, stride=2, padding=1), nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.dim = dim

    def forward(self, x):
        return self.net(x).flatten(1)


class Net(nn.Module):
    def __init__(self, cin=15, base=40, xi_dim=64, use_xi=True):
        super().__init__()
        self.use_xi = use_xi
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
        self.head = nn.Conv2d(c[0], 3, 3, padding=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def compute_xi(self, x):
        """Global state from the full frame — shared across tiles."""
        if not self.use_xi:
            return None
        return self.xi_enc(F.interpolate(x, scale_factor=0.25, mode="area"))

    def forward(self, x, xi=None):
        if self.use_xi and xi is None:
            xi = self.compute_xi(x)
        lr_up = x[:, :3]

        def f(mod, h, level):
            return mod(h, xi) if self.use_xi else h

        e0 = f(self.f0, self.e0(x), 0) if self.use_xi else self.e0(x)
        e1_ = self.e1(F.avg_pool2d(e0, 2)); e1 = f(self.f1, e1_, 1) if self.use_xi else e1_
        e2_ = self.e2(F.avg_pool2d(e1, 2)); e2 = f(self.f2, e2_, 2) if self.use_xi else e2_
        e3_ = self.e3(F.avg_pool2d(e2, 2)); e3 = f(self.f3, e3_, 3) if self.use_xi else e3_

        m_ = self.mid(e3); m = f(self.fm, m_, 4) if self.use_xi else m_

        d3 = F.interpolate(m, size=e3.shape[-2:], mode="nearest")
        d3 = self.d3(torch.cat([d3, e3], 1))
        d2 = F.interpolate(d3, size=e2.shape[-2:], mode="nearest")
        d2 = self.d2(torch.cat([d2, e2], 1))
        d1 = F.interpolate(d2, size=e1.shape[-2:], mode="nearest")
        d1 = self.d1(torch.cat([d1, e1], 1))
        d0 = F.interpolate(d1, size=e0.shape[-2:], mode="nearest")
        d0 = self.d0(torch.cat([d0, e0], 1))

        out = self.head(d0)
        out = F.interpolate(out, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return torch.clamp(lr_up + out, 0, 1), xi


def count_params(m):
    return sum(p.numel() for p in m.parameters())


if __name__ == "__main__":
    net = Net().cuda()
    print("params:", count_params(net) / 1e6, "M")
    x = torch.rand(2, 15, 360, 640, device="cuda")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        y, xi = net(x)
    print("out", y.shape, y.dtype, "xi", xi.shape)
    torch.cuda.synchronize()
    print("vram MB:", torch.cuda.max_memory_allocated() / 1024**2)
