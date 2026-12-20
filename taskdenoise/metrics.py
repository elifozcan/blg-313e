"""Görüntü kalitesi, segmentasyon ve frekans/sınır metrikleri."""
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import binary_erosion, distance_transform_edt

from .losses import sobel_magnitude


# ---------- görüntü kalitesi ----------
def psnr(den, clean):
    """Dilim başına PSNR (tüm kanallar), dilimler üzerinde ortalama. [0,1] aralığı."""
    mse = ((den.clamp(0, 1) - clean) ** 2).mean((1, 2, 3)).clamp_min(1e-10)
    return (10 * torch.log10(1.0 / mse)).mean().item()


def _gauss_win(size=11, sigma=1.5):
    g = torch.arange(size, dtype=torch.float32) - size // 2
    g = torch.exp(-g ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None]


def ssim(den, clean, size=11):
    x, y = den.clamp(0, 1), clean
    C = x.shape[1]
    w = _gauss_win(size).to(x).repeat(C, 1, 1, 1)
    f = lambda t: F.conv2d(t, w, groups=C)
    mx, my = f(x), f(y)
    sxx, syy, sxy = f(x * x) - mx ** 2, f(y * y) - my ** 2, f(x * y) - mx * my
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx ** 2 + my ** 2 + c1) * (sxx + syy + c2))
    return s.mean().item()


# ---------- segmentasyon ----------
def dice(pred, gt):
    s = pred.sum() + gt.sum()
    return float(2 * (pred & gt).sum() / s) if s > 0 else 1.0


def _surface(m):
    return m & ~binary_erosion(m)


def hd95(pred, gt, spacing=1.0):
    """3D yüzey mesafelerinin %95'lik dilimi. Boş tahminde hacim köşegeni döner."""
    if not gt.any():
        return float("nan")
    if not pred.any():
        return float(np.linalg.norm(np.array(gt.shape) * spacing))
    sp, sg = _surface(pred), _surface(gt)
    d1 = distance_transform_edt(~sg, sampling=spacing)[sp]
    d2 = distance_transform_edt(~sp, sampling=spacing)[sg]
    return float(np.percentile(np.concatenate([d1, d2]), 95))


def volume_error(pred, gt):
    """(mutlak %, işaretli %) göreli tümör hacmi hatası."""
    v_gt = max(int(gt.sum()), 1)
    signed = 100.0 * (int(pred.sum()) - v_gt) / v_gt
    return abs(signed), signed


# ---------- frekans analizi ----------
def _radial_index(H, W, nbins):
    fy = torch.fft.fftfreq(H)[:, None]
    fx = torch.fft.fftfreq(W)[None, :]
    r = torch.sqrt(fx ** 2 + fy ** 2) / 0.5  # Nyquist = 1
    return (r.clamp(max=0.9999) * nbins).long()


def error_spectrum(err, nbins=16):
    """Hata görüntüsünün radyal güç spektrumu. Toplamı MSE'ye eşittir (Parseval).

    err: (N,C,H,W) -> (nbins,) ; bin i, [i/nbins, (i+1)/nbins) Nyquist bandı.
    """
    H, W = err.shape[-2:]
    p = (torch.fft.fft2(err).abs() ** 2).mean((0, 1)) / (H * W) ** 2
    idx = _radial_index(H, W, nbins)
    return torch.bincount(idx.flatten(), weights=p.flatten(), minlength=nbins)


def band_errors(spec):
    n = len(spec)
    lo, mid = int(0.25 * n), int(0.60 * n)
    return {"freq_mse_low": spec[:lo].sum().item(), "freq_mse_mid": spec[lo:mid].sum().item(),
            "freq_mse_high": spec[mid:].sum().item()}


# ---------- tümör sınırı ----------
def boundary_band(mask, width=3):
    """(N,1,H,W) ikili maske -> sınır çevresi bandı (dilate - erode)."""
    k = 2 * width + 1
    m = mask.float()
    dil = F.max_pool2d(m, k, 1, width)
    ero = -F.max_pool2d(-m, k, 1, width)
    return (dil - ero) > 0


def boundary_metrics(den, clean, lab):
    """Sınır bandındaki MAE ve Sobel gradyan oranı (1 = kenar keskinliği korunmuş)."""
    band = boundary_band(lab)
    if band.sum() == 0:
        return {"boundary_mae": float("nan"), "boundary_grad_ratio": float("nan")}
    b = band.expand_as(clean)
    mae = (den.clamp(0, 1) - clean).abs()[b].mean().item()
    gd, gc = sobel_magnitude(den.clamp(0, 1))[b].mean(), sobel_magnitude(clean)[b].mean()
    return {"boundary_mae": mae, "boundary_grad_ratio": (gd / gc.clamp_min(1e-8)).item()}
