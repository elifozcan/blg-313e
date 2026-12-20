"""MSD Task01_BrainTumour'u indirip data/ altına açar (MONAI'nin S3 aynası, ~7 GB, kaldığı yerden devam eder).

    python scripts/download_msd.py            # -> data/Task01_BrainTumour
Resmi kaynak: http://medicaldecathlon.com — indirme başarısız olursa oradan indirip
data/Task01_BrainTumour/ altında dataset.json, imagesTr/, labelsTr/ olacak şekilde açın.
"""
import argparse
import tarfile
import urllib.request
from pathlib import Path

URL = "https://msd-for-monai.s3-us-west-2.amazonaws.com/Task01_BrainTumour.tar"

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="data")
ap.add_argument("--url", default=URL)
a = ap.parse_args()

out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
tar_path = out / "Task01_BrainTumour.tar"
target = out / "Task01_BrainTumour"

if (target / "dataset.json").exists():
    raise SystemExit(f"Zaten mevcut: {target}")

done = tar_path.stat().st_size if tar_path.exists() else 0
req = urllib.request.Request(a.url, headers={"Range": f"bytes={done}-"} if done else {})
with urllib.request.urlopen(req) as r:
    resumed = r.status == 206
    got = done if resumed else 0
    total = int(r.headers.get("Content-Length", 0)) + got
    with open(tar_path, "ab" if resumed else "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
            got += len(chunk)
            print(f"\r{got / 1e9:.2f}/{total / 1e9:.2f} GB", end="", flush=True)
print("\nAçılıyor...")
with tarfile.open(tar_path) as t:
    t.extractall(out)
assert (target / "dataset.json").exists(), "dataset.json bulunamadı; arşiv yapısını kontrol edin"
print("Hazır:", target)
