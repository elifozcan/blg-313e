"""Denoiser U-Net eğitimi.

  --mode pixel : yalnızca L1 (pixel-wise kayıp)
  --mode task  : L1 + dondurulmuş segmenterden Dice/BCE (TÜMÖR ETİKETİ KULLANIR)
  --mode dino  : Sobel kenar ağırlıklı DINOv2 özellik kaybı (ETİKETSİZ, önerilen)
  --mode dino_nosobel : ablation — aynı kayıp, Sobel ağırlığı yok (sobel_alpha = 0)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from taskdenoise.common import get_device, load_config, seed_everything
from taskdenoise.data import SliceDataset
from taskdenoise.losses import SobelDinoLoss, TaskAwareLoss
from taskdenoise.methods import _load
from taskdenoise.models import build_denoiser, build_segmenter
from taskdenoise.noise import add_rician, sample_sigma, seeded_generator
from taskdenoise.training import fit, make_loader

import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/default.yaml")
ap.add_argument("--mode", choices=["pixel", "task", "dino", "dino_nosobel"], required=True)
a = ap.parse_args()

cfg = load_config(a.config)
seed_everything(cfg["seed"])
device = get_device(cfg["device"])
tcfg = cfg["train"]["den"]
levels = cfg["noise"]["levels"]
runs = Path(cfg["paths"]["runs_dir"])

train = SliceDataset(cfg, "train", augment=True, oversample=cfg["data"]["tumor_oversample"])
val = SliceDataset(cfg, "val")
model = build_denoiser(cfg)

if a.mode == "pixel":
    criterion = None
elif a.mode == "task":
    seg = _load(build_segmenter(cfg), runs / "seg_clean" / "best.pt", device)
    criterion = TaskAwareLoss(seg, **cfg["loss"]["task"]).to(device)
else:
    dcfg = dict(cfg["loss"]["dino"])
    if a.mode == "dino_nosobel":
        dcfg["sobel_alpha"] = 0.0
    criterion = SobelDinoLoss(**dcfg).to(device)

val_gen = {"g": None}


def step(batch, training):
    x, y = (t.to(device) for t in batch)
    if training:
        noisy = add_rician(x, sample_sigma(len(x), levels, device))
    else:  # doğrulamada sabit gürültü: seviyeler döngüsel
        if val_gen["g"] is None:
            val_gen["g"] = seeded_generator("val", 0)
        sig = x.new_tensor([levels[i % len(levels)] for i in range(len(x))]).view(-1, 1, 1, 1)
        noisy = add_rician(x, sig, val_gen["g"])
    den = model(noisy)
    if a.mode == "pixel":
        loss = F.l1_loss(den, x)
        return loss, {}
    if a.mode == "task":
        return criterion(den, x, y)
    return criterion(den, x)


print(f"den_{a.mode}: device={device}, train slices={len(train)}, val slices={len(val)}")
vl = make_loader(val, tcfg, False)


class _ValLoader:
    """Her doğrulama turunda aynı gürültüyü üretmek için generator'ı sıfırlar."""

    def __iter__(self):
        val_gen["g"] = None
        return iter(vl)


fit(model, step, make_loader(train, tcfg, True), _ValLoader(), tcfg, device, runs / f"den_{a.mode}")
