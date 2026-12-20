"""MSD NIfTI -> işlenmiş dilim önbelleği + hasta düzeyinde train/val/test split."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from taskdenoise.common import load_config
from taskdenoise.data import prepare

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/default.yaml")
a = ap.parse_args()
prepare(load_config(a.config))
