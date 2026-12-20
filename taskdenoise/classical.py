"""Klasik denoiserlar: NLM, BM3D, Perona-Malik anisotropik difüzyon.

Hepsi (N,C,H,W) torch tensörü + sigma alır, aynı biçimde döndürür (CPU).
Gürültü std'si (sigma) biliniyor varsayılır (oracle); Rician -> Gauss yaklaşımı yapılır.
"""
import numpy as np
import torch
from joblib import Parallel, delayed
from skimage.restoration import denoise_nl_means

N_JOBS = {"n": -1}


def set_n_jobs(n):
    N_JOBS["n"] = n


def _per_channel(fn):
    def run(x, sigma):
        arr = x.detach().cpu().numpy().astype(np.float32)
        N, C = arr.shape[:2]
        res = Parallel(n_jobs=N_JOBS["n"])(delayed(fn)(arr[n, c], sigma) for n in range(N) for c in range(C))
        return torch.from_numpy(np.stack(res).reshape(arr.shape).astype(np.float32))
    return run


def make_nlm(patch_size=5, patch_distance=6, h_factor=0.8):
    def f(img, sigma):
        return denoise_nl_means(img, patch_size=patch_size, patch_distance=patch_distance,
                                h=h_factor * sigma, sigma=sigma, fast_mode=True)
    return _per_channel(f)


def make_bm3d():
    import bm3d

    def f(img, sigma):
        return bm3d.bm3d(img, sigma_psd=sigma, stage_arg=bm3d.BM3DStages.ALL_STAGES)
    return _per_channel(f)


def make_aniso(iters=15, gamma=0.15, kappa_factor=2.0):
    def f(img, sigma):
        u = img.copy()
        kappa = max(kappa_factor * sigma, 0.02)
        for _ in range(iters):
            p = np.pad(u, 1, mode="edge")
            dn, ds = p[:-2, 1:-1] - u, p[2:, 1:-1] - u
            de, dw = p[1:-1, 2:] - u, p[1:-1, :-2] - u
            g = lambda d: np.exp(-(d / kappa) ** 2)  # Perona-Malik (üstel)
            u = u + gamma * (g(dn) * dn + g(ds) * ds + g(de) * de + g(dw) * dw)
        return u
    return _per_channel(f)
