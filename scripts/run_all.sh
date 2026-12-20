#!/usr/bin/env bash
# Tüm deney hattı. Kullanım: bash scripts/run_all.sh [configs/default.yaml|configs/smoke.yaml]
set -euo pipefail
CFG="${1:-configs/default.yaml}"

if [[ "$CFG" == *smoke* ]]; then python scripts/00_make_synthetic.py --config "$CFG"; fi
python scripts/01_prepare_data.py       --config "$CFG"
python scripts/02_train_segmenter.py    --config "$CFG"            # seg_clean (dondurulacak)
python scripts/02_train_segmenter.py    --config "$CFG" --noisy    # seg_noisy
python scripts/03_train_denoiser.py     --config "$CFG" --mode pixel
python scripts/03_train_denoiser.py     --config "$CFG" --mode task
python scripts/03_train_denoiser.py     --config "$CFG" --mode dino
python scripts/03_train_denoiser.py     --config "$CFG" --mode dino_nosobel   # ablation
python scripts/04_evaluate.py           --config "$CFG"
python scripts/05_summarize.py          --config "$CFG"
python scripts/06_qualitative.py        --config "$CFG"
