"""MSD Task01_BrainTumour formatında (imagesTr/labelsTr/dataset.json) sahte veri üretir.

Gerçek veri yokken tüm pipeline'ı denemek içindir. Görüntü: (H, W, D, 4) [FLAIR, T1w, T1gd, T2w],
etiket: (H, W, D) -> 0 arka plan, 1 ödem, 2 non-enhancing, 3 enhancing.
"""
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import gaussian_filter

from .common import write_json


def _ellipsoid(shape, center, radii):
    grids = np.meshgrid(*[np.arange(s) for s in shape], indexing="ij")
    d = sum(((g - c) / r) ** 2 for g, c, r in zip(grids, center, radii))
    return d


def make_case(shape, rng):
    H, W, D = shape
    brain_d = _ellipsoid(shape, (H / 2, W / 2, D / 2), (0.40 * H, 0.46 * W, 0.50 * D))
    brain = brain_d < 1.0

    tex = [gaussian_filter(rng.standard_normal(shape), s) for s in (1.5, 1.5, 1.5, 1.5)]
    tex = [(t - t.mean()) / (t.std() + 1e-8) for t in tex]
    # gri/beyaz madde benzeri düşük frekanslı doku + modaliteye özgü kontrast
    base = [0.55, 0.45, 0.50, 0.40]
    amp = [0.08, 0.10, 0.09, 0.07]
    img = np.stack([brain * (b + a * t) for b, a, t in zip(base, amp, tex)], -1)

    c = np.array([rng.uniform(0.35, 0.65) * s for s in shape])
    r = np.array([rng.uniform(0.10, 0.18) * s for s in shape])
    r[2] = max(r[2], 2.0)
    warp = gaussian_filter(rng.standard_normal(shape), 3) * 0.25
    d = _ellipsoid(shape, c, r) + warp
    edema = (d < 1.0) & brain
    non_enh = (d < 0.45) & brain
    enh = (d < 0.45) & (d > 0.20) & brain

    label = np.zeros(shape, np.uint8)
    label[edema] = 1
    label[non_enh] = 2
    label[enh] = 3

    # FLAIR/T2: ödem parlak; T1gd: enhancing parlak; T1: tümör koyu
    img[..., 0] += 0.35 * edema
    img[..., 3] += 0.30 * edema
    img[..., 1] -= 0.12 * non_enh
    img[..., 2] += 0.50 * enh - 0.05 * non_enh
    img = gaussian_filter(img, (0.7, 0.7, 0.7, 0)) * brain[..., None]
    img = np.clip(img, 0, None) * 1000.0
    return img.astype(np.float32), label


def generate(out_dir, n_patients=14, shape=(64, 64, 16), seed=0):
    out = Path(out_dir)
    (out / "imagesTr").mkdir(parents=True, exist_ok=True)
    (out / "labelsTr").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    entries = []
    for i in range(n_patients):
        name = f"BRATS_{i + 1:03d}.nii.gz"
        img, lab = make_case(shape, rng)
        nib.save(nib.Nifti1Image(img, np.eye(4)), out / "imagesTr" / name)
        nib.save(nib.Nifti1Image(lab, np.eye(4)), out / "labelsTr" / name)
        entries.append({"image": f"./imagesTr/{name}", "label": f"./labelsTr/{name}"})
    write_json(out / "dataset.json", {
        "name": "BRATS", "modality": {"0": "FLAIR", "1": "T1w", "2": "t1gd", "3": "T2w"},
        "labels": {"0": "background", "1": "edema", "2": "non-enhancing tumor", "3": "enhancing tumour"},
        "numTraining": n_patients, "training": entries})
    return out
