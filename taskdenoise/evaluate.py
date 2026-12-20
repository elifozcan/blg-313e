"""Test hastaları üzerinde tüm yöntemleri tüm gürültü seviyelerinde değerlendirir."""
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from . import metrics as M
from .data import load_split, load_volume
from .methods import build_all
from .noise import add_rician, seeded_generator

NBINS = 16


@torch.no_grad()
def _chunks(fn, x, bs):
    return torch.cat([fn(x[i:i + bs]) for i in range(0, len(x), bs)])


@torch.no_grad()
def segment(seg, x, bs, device):
    out = [(torch.sigmoid(seg(x[i:i + bs].to(device))) > 0.5).cpu() for i in range(0, len(x), bs)]
    return torch.cat(out)[:, 0].numpy()


def evaluate(cfg, device):
    levels = cfg["noise"]["levels"]
    bs = cfg["eval"]["batch_size"]
    methods, denoisers, segmenters = build_all(cfg, device)
    print("yöntemler:", list(methods))

    pids = load_split(cfg, "test")
    if cfg["eval"]["max_test_patients"]:
        pids = pids[: cfg["eval"]["max_test_patients"]]

    rows, spectra = [], {}
    for pid in tqdm(pids, desc="hastalar"):
        clean, lab, _ = load_volume(cfg, pid)
        stride = cfg["eval"]["slice_stride"]
        clean, lab = clean[::stride], lab[::stride]
        clean = torch.from_numpy(clean)
        gt = lab > 0
        gt_t = torch.from_numpy(gt)[:, None]
        spacing = float(cfg["eval"]["hd95_spacing"])
        for level in levels:
            noisy = add_rician(clean, level, seeded_generator(pid, level))
            cache = {}
            for name, (dkey, skey) in methods.items():
                if dkey is None:
                    den = clean
                else:
                    if dkey not in cache:
                        cache[dkey] = _chunks(lambda x: denoisers[dkey](x, level), noisy, bs)
                    den = cache[dkey]
                pred = segment(segmenters[skey], den, bs, device)
                v_abs, v_sgn = M.volume_error(pred, gt)
                spec = M.error_spectrum(den.clamp(0, 1) - clean, NBINS)
                row = {"pid": pid, "level": level, "method": name,
                       "psnr": M.psnr(den, clean), "ssim": M.ssim(den, clean),
                       "dice": M.dice(pred, gt), "hd95": M.hd95(pred, gt, spacing),
                       "vol_err_abs_pct": v_abs, "vol_err_signed_pct": v_sgn,
                       **M.band_errors(spec), **M.boundary_metrics(den, clean, gt_t)}
                rows.append(row)
                spectra.setdefault(f"{name}|{level}", []).append(spec.numpy())

    df = pd.DataFrame(rows)
    spectra = {k: np.mean(v, 0) for k, v in spectra.items()}
    return df, spectra
