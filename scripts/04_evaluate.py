"""Tüm yöntemleri test hastalarında değerlendirir -> results/results.csv, error_spectra.npz"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from taskdenoise.common import get_device, load_config, seed_everything
from taskdenoise.evaluate import evaluate

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/default.yaml")
a = ap.parse_args()
cfg = load_config(a.config)
seed_everything(cfg["seed"])

df, spectra = evaluate(cfg, get_device(cfg["device"]))
out = Path(cfg["paths"]["results_dir"])
out.mkdir(parents=True, exist_ok=True)
df.to_csv(out / "results.csv", index=False)
np.savez(out / "error_spectra.npz", **{k.replace("|", "__"): v for k, v in spectra.items()})
print(df.groupby("method")[["psnr", "ssim", "dice", "hd95", "vol_err_abs_pct"]].mean().round(3))
print("kaydedildi:", out)
