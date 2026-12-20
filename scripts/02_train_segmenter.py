"""Segmentasyon U-Net eğitimi.

  (varsayılan)  seg_clean : temiz görüntülerle eğitilir, denoising deneylerinde DONDURULUR [4]
  --noisy       seg_noisy : rastgele Rician seviyeleriyle gürültülü görüntüler üzerinde eğitilir
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from taskdenoise.common import get_device, load_config, seed_everything
from taskdenoise.data import SliceDataset
from taskdenoise.losses import dice_bce_loss
from taskdenoise.models import build_segmenter
from taskdenoise.noise import add_rician, sample_sigma
from taskdenoise.training import fit, make_loader

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/default.yaml")
ap.add_argument("--noisy", action="store_true")
a = ap.parse_args()

cfg = load_config(a.config)
seed_everything(cfg["seed"])
device = get_device(cfg["device"])
tcfg = cfg["train"]["seg"]
levels = cfg["noise"]["levels"]

train = SliceDataset(cfg, "train", augment=True, oversample=cfg["data"]["tumor_oversample"])
val = SliceDataset(cfg, "val")
model = build_segmenter(cfg)


def step(batch, training):
    x, y = (t.to(device) for t in batch)
    if a.noisy:
        x = add_rician(x, sample_sigma(len(x), levels, device))
    loss = dice_bce_loss(model(x), y)
    return loss, {}


name = "seg_noisy" if a.noisy else "seg_clean"
print(f"{name}: device={device}, train slices={len(train)}, val slices={len(val)}")
fit(model, step, make_loader(train, tcfg, True), make_loader(val, tcfg, False), tcfg, device,
    Path(cfg["paths"]["runs_dir"]) / name)
