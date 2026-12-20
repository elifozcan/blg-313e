"""Karşılaştırılan yöntemler: (denoiser, segmenter) çiftleri."""
import warnings
from pathlib import Path

import torch

from . import classical
from .classical import set_n_jobs
from .models import build_denoiser, build_segmenter

# yöntem -> (denoiser anahtarı, segmenter anahtarı)
METHODS = {
    "clean":      (None,          "seg_clean"),  # üst sınır: temiz girdi
    "none":       ("identity",    "seg_clean"),  # gürültülü girdi, denoising yok
    "nlm":        ("nlm",         "seg_clean"),
    "bm3d":       ("bm3d",        "seg_clean"),
    "aniso":      ("aniso",       "seg_clean"),
    "unet_pixel": ("unet_pixel",  "seg_clean"),
    "task_aware": ("task_aware",  "seg_clean"),  # etiketli
    "dino_free":  ("dino_free",   "seg_clean"),  # önerilen, etiketsiz
    "dino_nosobel": ("dino_nosobel", "seg_clean"),  # ablation: Sobel ağırlığı yok (alpha=0)
    "seg_noisy":  ("identity",    "seg_noisy"),  # gürültülü veriyle eğitilmiş segmenter
}
# denoiser anahtarı -> eğitim modu (runs/<mode>/best.pt)
LEARNED = {"unet_pixel": "pixel", "task_aware": "task", "dino_free": "dino", "dino_nosobel": "dino_nosobel"}
SEGMENTERS = {"seg_clean": "seg_clean", "seg_noisy": "seg_noisy"}


def _load(model, path, device):
    model.load_state_dict(torch.load(path, map_location="cpu"))
    return model.to(device).eval()


def _wrap(net, device):
    @torch.no_grad()
    def run(x, sigma):
        return net(x.to(device)).cpu()
    return run


def build_all(cfg, device):
    """Mevcut checkpoint'lere göre kullanılabilir yöntemleri kurar. -> (methods, denoisers, segmenters)"""
    runs = Path(cfg["paths"]["runs_dir"])
    segmenters = {}
    for key in SEGMENTERS:
        p = runs / key / "best.pt"
        if p.exists():
            segmenters[key] = _load(build_segmenter(cfg), p, device)
    ccfg = dict(cfg["classical"])
    set_n_jobs(ccfg.pop("n_jobs", -1))
    denoisers = {"identity": lambda x, s: x,
                 "nlm": classical.make_nlm(**ccfg["nlm"]),
                 "bm3d": classical.make_bm3d(),
                 "aniso": classical.make_aniso(**ccfg["aniso"])}
    for key, mode in LEARNED.items():
        p = runs / f"den_{mode}" / "best.pt"
        if p.exists():
            net = _load(build_denoiser(cfg), p, device)
            denoisers[key] = _wrap(net, device)

    methods = {}
    for m in cfg["eval"]["methods"]:
        d, s = METHODS[m]
        if (d is not None and d not in denoisers) or s not in segmenters:
            warnings.warn(f"'{m}' atlandı (checkpoint yok)")
            continue
        methods[m] = (d, s)
    return methods, denoisers, segmenters
