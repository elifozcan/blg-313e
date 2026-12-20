"""DINOv2'yi önceden indirir/önbelleğe alır ve gerçek bir ileri geçiş ile doğrular.

Eğitimden önce internet olan makinede bir kez çalıştırın:
    python scripts/download_dino.py --config configs/default.yaml

Çevrimdışı çalışacaksanız indirilen dosyaları taşıyın (README'ye bakın).
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from taskdenoise.common import get_device, load_config
from taskdenoise.losses import DinoFeatures

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/default.yaml")
a = ap.parse_args()
cfg = load_config(a.config)
d = cfg["loss"]["dino"]
if d["backbone"] == "random_conv":
    sys.exit("backbone random_conv; indirilecek bir şey yok (smoke ayarı).")

device = get_device(cfg["device"])
feat = DinoFeatures(d["backbone"], d["input_size"], d["layers"], d["weights_path"], d["repo_dir"]).to(device)
x = torch.rand(2, 1, 192, 192, device=device)
with torch.no_grad():
    outs = feat(x)
print(f"OK: {d['backbone']} yüklendi, device={device}")
for l, o in zip(d["layers"], outs):
    print(f"  katman {l}: {tuple(o.shape)}")
print("Önbellek:", torch.hub.get_dir())
