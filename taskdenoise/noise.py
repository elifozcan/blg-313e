import zlib

import torch


def add_rician(x, sigma, generator=None):
    """Magnitude MR gürültüsü: gerçek ve sanal kanala Gauss gürültüsü ekleyip büyüklüğü al.

    x: (B,C,H,W) [0,1]; sigma: float veya (B,1,1,1) tensör (maks. yoğunluğun oranı).
    generator verilirse (CPU) gürültü tekrarlanabilir olur.
    """
    if generator is None:
        n1, n2 = torch.randn_like(x), torch.randn_like(x)
    else:
        n1 = torch.randn(x.shape, generator=generator).to(x.device)
        n2 = torch.randn(x.shape, generator=generator).to(x.device)
    return torch.sqrt((x + sigma * n1) ** 2 + (sigma * n2) ** 2)


def seeded_generator(*keys):
    g = torch.Generator()
    g.manual_seed(zlib.crc32("-".join(map(str, keys)).encode()))
    return g


def sample_sigma(batch, levels, device):
    """Eğitimde örnek başına [min(levels), max(levels)] aralığından düzgün sigma."""
    lo, hi = min(levels), max(levels)
    return (lo + (hi - lo) * torch.rand(batch, 1, 1, 1, device=device))
