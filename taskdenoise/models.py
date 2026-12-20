import torch
import torch.nn as nn
import torch.nn.functional as F


def _block(i, o):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(min(8, o), o), nn.SiLU(),
        nn.Conv2d(o, o, 3, padding=1), nn.GroupNorm(min(8, o), o), nn.SiLU())


class UNet(nn.Module):
    def __init__(self, in_ch=4, out_ch=1, base=32, depth=4):
        super().__init__()
        self.depth = depth
        chs = [base * 2 ** i for i in range(depth)]
        self.enc = nn.ModuleList([_block(in_ch if i == 0 else chs[i - 1], c) for i, c in enumerate(chs)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(chs[i], chs[i - 1], 2, stride=2) for i in range(depth - 1, 0, -1)])
        self.dec = nn.ModuleList([_block(chs[i - 1] * 2, chs[i - 1]) for i in range(depth - 1, 0, -1)])
        self.head = nn.Conv2d(chs[0], out_ch, 1)

    def forward(self, x):
        H, W = x.shape[-2:]
        m = 2 ** (self.depth - 1)
        x = F.pad(x, (0, (-W) % m, 0, (-H) % m), mode="reflect")
        skips = []
        for i, e in enumerate(self.enc):
            x = e(x)
            if i < self.depth - 1:
                skips.append(x)
                x = F.max_pool2d(x, 2)
        for up, dec in zip(self.up, self.dec):
            x = dec(torch.cat([up(x), skips.pop()], 1))
        return self.head(x)[..., :H, :W]


class Segmenter(UNet):
    def __init__(self, in_ch=4, base=32, depth=4):
        super().__init__(in_ch, 1, base, depth)  # logit (whole tumor)


class Denoiser(UNet):
    """Artık (gürültü) öğrenir: çıktı = girdi - tahmin edilen gürültü."""

    def __init__(self, ch=4, base=32, depth=4):
        super().__init__(ch, ch, base, depth)

    def forward(self, x):
        return x - super().forward(x)


def build_segmenter(cfg, in_ch=4):
    return Segmenter(in_ch, **cfg["model"]["seg"])


def build_denoiser(cfg, ch=4):
    return Denoiser(ch, **cfg["model"]["den"])
