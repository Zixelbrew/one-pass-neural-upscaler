"""PatchGAN discriminator for adversarial fine-tuning.

Judges 70x70 patches: outputs a map of "how real" scores, one per patch, which
keeps the generator local (sharpness comes from local statistics rather than
from one global verdict). Light enough to train on a 3060 alongside the
generator.

Input: RGB in [-1,1] at full resolution.
"""
import torch
import torch.nn as nn


class PatchDisc(nn.Module):
    def __init__(self, cin=3, base=48, n_layers=3):
        super().__init__()
        layers = [nn.Conv2d(cin, base, 4, 2, 1), nn.LeakyReLU(0.2, True)]
        mult = 1
        for i in range(1, n_layers):
            prev, mult = mult, min(2 ** i, 8)
            layers += [nn.Conv2d(base * prev, base * mult, 4, 2, 1, bias=False),
                       nn.BatchNorm2d(base * mult),
                       nn.LeakyReLU(0.2, True)]
        # stride-1 tail keeps the receptive field local (PatchGAN convention)
        layers += [nn.Conv2d(base * mult, base * min(2 ** n_layers, 8), 4, 1, 1, bias=False),
                   nn.BatchNorm2d(base * min(2 ** n_layers, 8)),
                   nn.LeakyReLU(0.2, True),
                   nn.Conv2d(base * min(2 ** n_layers, 8), 1, 4, 1, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def hinge_d(real_logits, fake_logits):
    """Hinge loss for the discriminator."""
    return (torch.relu(1.0 - real_logits).mean()
            + torch.relu(1.0 + fake_logits).mean())


def hinge_g(fake_logits):
    """Hinge loss for the generator (non-saturating variant)."""
    return -fake_logits.mean()


if __name__ == "__main__":
    d = PatchDisc().cuda()
    n = sum(p.numel() for p in d.parameters())
    print(f"disc params: {n / 1e6:.3f} M")
    x = torch.rand(2, 3, 256, 256, device="cuda")
    y = d(x)
    print("patch map:", tuple(y.shape))
