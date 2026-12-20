"""Niteliksel şekil: bir test hastasında tümör dilimi için tüm yöntemler (FLAIR, hata haritası, segmentasyon)."""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from taskdenoise.common import get_device, load_config, seed_everything
from taskdenoise.data import load_split, load_volume
from taskdenoise.evaluate import segment
from taskdenoise.methods import build_all
from taskdenoise.noise import add_rician, seeded_generator

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/default.yaml")
a = ap.parse_args()
cfg = load_config(a.config)
seed_everything(cfg["seed"])
device = get_device(cfg["device"])
q = cfg["eval"]["qualitative"]
methods, denoisers, segmenters = build_all(cfg, device)

pid = load_split(cfg, "test")[q["patient_index"]]
clean, lab, _ = load_volume(cfg, pid)
z = int(np.argmax((lab > 0).reshape(len(lab), -1).sum(1)))
c = torch.from_numpy(clean[z:z + 1])
gt = lab[z] > 0
noisy = add_rician(c, q["level"], seeded_generator(pid, q["level"]))

fig, axs = plt.subplots(3, len(methods), figsize=(2.2 * len(methods), 6.6), squeeze=False)
for j, (name, (dkey, skey)) in enumerate(methods.items()):
    den = c if dkey is None else denoisers[dkey](noisy, q["level"])
    pred = segment(segmenters[skey], den, 1, device)[0]
    img = den[0, 0].clamp(0, 1).numpy()
    axs[0, j].imshow(img, cmap="gray", vmin=0, vmax=1)
    axs[0, j].set_title(name, fontsize=8)
    axs[1, j].imshow((den[0, 0].clamp(0, 1) - c[0, 0]).abs().numpy(), cmap="magma", vmin=0, vmax=0.2)
    axs[2, j].imshow(img, cmap="gray", vmin=0, vmax=1)
    axs[2, j].contour(gt, [0.5], colors="lime", linewidths=0.8)
    if pred.any():
        axs[2, j].contour(pred, [0.5], colors="red", linewidths=0.8)
for ax in axs.ravel():
    ax.axis("off")
axs[0, 0].text(-0.05, 0.5, "FLAIR", transform=axs[0, 0].transAxes, rotation=90, va="center", ha="right")
axs[1, 0].text(-0.05, 0.5, "|hata|", transform=axs[1, 0].transAxes, rotation=90, va="center", ha="right")
axs[2, 0].text(-0.05, 0.5, "GT(yeşil)/Tahmin(kırmızı)", transform=axs[2, 0].transAxes, rotation=90, va="center", ha="right", fontsize=7)
plt.suptitle(f"{pid}, dilim {z}, σ={q['level']:.2f}")
plt.tight_layout()
out = Path(cfg["paths"]["results_dir"]) / "figures"
out.mkdir(parents=True, exist_ok=True)
plt.savefig(out / "qualitative.png", dpi=150)
print("kaydedildi:", out / "qualitative.png")
