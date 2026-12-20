"""MSD NIfTI -> dilim-öncelikli .npy önbelleği + hasta düzeyinde split."""
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from torch.utils.data import Dataset

from .common import read_json, write_json


def _center_crop_pad(a, size):
    """Son iki ekseni (H, W) size x size yapar."""
    H, W = a.shape[-2:]
    out = np.zeros(a.shape[:-2] + (size, size), a.dtype)
    sh, sw = max((H - size) // 2, 0), max((W - size) // 2, 0)
    dh, dw = max((size - H) // 2, 0), max((size - W) // 2, 0)
    h, w = min(H, size), min(W, size)
    out[..., dh:dh + h, dw:dw + w] = a[..., sh:sh + h, sw:sw + w]
    return out


def normalize_volume(img):
    """Modalite başına: beyin maskesi içinde %99.5 persentil ile [0,1]'e ölçekle, arka plan 0."""
    out = np.zeros_like(img, dtype=np.float32)
    for c in range(img.shape[1]):
        v = img[:, c]
        m = v > 0
        if m.sum() == 0:
            continue
        p = np.percentile(v[m], 99.5)
        out[:, c] = np.clip(v / max(p, 1e-8), 0, 1) * m
    return out


def prepare(cfg):
    raw = Path(cfg["paths"]["raw_dir"])
    proc = Path(cfg["paths"]["processed_dir"])
    proc.mkdir(parents=True, exist_ok=True)
    entries = read_json(raw / "dataset.json")["training"]
    if cfg["data"]["max_patients"]:
        entries = entries[: cfg["data"]["max_patients"]]
    size = cfg["data"]["crop_size"]

    meta = {}
    for e in entries:
        pid = Path(e["image"]).name.replace(".nii.gz", "")
        img = np.asarray(nib.load(raw / e["image"]).dataobj, dtype=np.float32)  # H,W,D,C
        lab = np.asarray(nib.load(raw / e["label"]).dataobj, dtype=np.uint8)    # H,W,D
        img = np.transpose(img, (2, 3, 0, 1))   # D,C,H,W
        lab = np.transpose(lab, (2, 0, 1))      # D,H,W
        img = normalize_volume(_center_crop_pad(img, size))
        lab = _center_crop_pad(lab, size)
        np.save(proc / f"{pid}_img.npy", img.astype(np.float16))
        np.save(proc / f"{pid}_lab.npy", lab)
        brain = (img.max(1) > 0).reshape(len(img), -1).mean(1)
        meta[pid] = {"brain_frac": brain.round(4).tolist(),
                     "tumor_px": (lab > 0).reshape(len(lab), -1).sum(1).tolist()}
        print(f"prepared {pid}: {tuple(img.shape)}")

    pids = sorted(meta)
    rng = np.random.default_rng(cfg["seed"])
    pids = [pids[i] for i in rng.permutation(len(pids))]
    s = cfg["data"]["split"]
    n_tr = max(int(round(s["train"] * len(pids))), 1)
    n_va = max(int(round(s["val"] * len(pids))), 1)
    splits = {"train": pids[:n_tr], "val": pids[n_tr:n_tr + n_va], "test": pids[n_tr + n_va:]}
    assert all(splits.values()), "split boş kaldı; daha fazla hasta gerekli"
    write_json(proc / "splits.json", splits)
    write_json(proc / "meta.json", meta)
    print({k: len(v) for k, v in splits.items()})


def load_split(cfg, name):
    return read_json(Path(cfg["paths"]["processed_dir"]) / "splits.json")[name]


def load_volume(cfg, pid):
    """(img D,4,H,W float32, lab D,H,W uint8, brain dilim indeksleri)"""
    proc = Path(cfg["paths"]["processed_dir"])
    img = np.load(proc / f"{pid}_img.npy").astype(np.float32)
    lab = np.load(proc / f"{pid}_lab.npy")
    meta = read_json(proc / "meta.json")[pid]
    keep = np.where(np.array(meta["brain_frac"]) >= cfg["data"]["min_brain_frac"])[0]
    return img[keep], lab[keep], keep


class SliceDataset(Dataset):
    """2D dilim dataseti: temiz (4,H,W) görüntü + ikili whole-tumor maskesi (1,H,W)."""

    def __init__(self, cfg, split, augment=False, oversample=1):
        self.proc = Path(cfg["paths"]["processed_dir"])
        meta = read_json(self.proc / "meta.json")
        self.augment = augment
        self.index = []
        for pid in load_split(cfg, split):
            for z, (b, t) in enumerate(zip(meta[pid]["brain_frac"], meta[pid]["tumor_px"])):
                if b >= cfg["data"]["min_brain_frac"]:
                    self.index += [(pid, z)] * (oversample if t > 0 else 1)
        self._cache = {}

    def _open(self, pid):
        if pid not in self._cache:
            self._cache[pid] = (np.load(self.proc / f"{pid}_img.npy", mmap_mode="r"),
                                np.load(self.proc / f"{pid}_lab.npy", mmap_mode="r"))
        return self._cache[pid]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        pid, z = self.index[i]
        img, lab = self._open(pid)
        x = torch.from_numpy(np.asarray(img[z], dtype=np.float32))
        y = torch.from_numpy((np.asarray(lab[z]) > 0).astype(np.float32))[None]
        if self.augment:
            if np.random.rand() < 0.5:
                x, y = x.flip(-1), y.flip(-1)
            if np.random.rand() < 0.5:
                x, y = x.flip(-2), y.flip(-2)
        return x, y
