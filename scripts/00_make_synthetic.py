"""Sentetik MSD-benzeri veri üretir (gerçek veri yokken). Kullanım: python scripts/00_make_synthetic.py --config configs/smoke.yaml"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from taskdenoise.common import load_config
from taskdenoise.synthetic import generate

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/smoke.yaml")
a = ap.parse_args()
cfg = load_config(a.config)
s = cfg["synthetic"]
print("yazıldı:", generate(cfg["paths"]["raw_dir"], s["n_patients"], tuple(s["shape"]), cfg["seed"]))
