# Task-Aware Denoising of Brain MRI

Proposal: *Task-Aware Denoising of Brain MRI: Preserving Tumor Boundaries with and without Segmentation Labels* (Elif Özcan, İTÜ).

Soru: (1) Daha iyi görüntü kalitesi (PSNR/SSIM) daha iyi tümör segmentasyonu demek mi? (2) Etiketsiz, Sobel kenar ağırlıklı DINOv2 özellik kaybı ile eğitilen denoiser, tümör etiketiyle eğitilene yakın sınır korunumu sağlar mı?

## Hızlı başlangıç

```bash
pip install -r requirements.txt

# Veri YOKKEN: sentetik MSD-formatlı veriyle tüm hattı dene (~3 dk)
bash scripts/run_all.sh configs/smoke.yaml

# Gerçek veri + gerçek DINOv2 (internet gerekir):
python scripts/download_msd.py          # ~7 GB -> data/Task01_BrainTumour (kaldığı yerden devam eder)
python scripts/download_dino.py         # DINOv2'yi indirir ve ileri geçişle doğrular
bash scripts/run_all.sh configs/default.yaml
```

**DINOv2 kendiliğinden iner mi?** Evet: `torch.hub`, ilk kullanımda kodu GitHub'dan (`facebookresearch/dinov2`), ağırlığı `dl.fbaipublicfiles.com`'dan indirir ve `~/.cache/torch/hub` altında saklar; sonraki çalıştırmalarda tekrar inmez. Bu yüzden ilk çalıştırmada internet gerekir; `download_dino.py` bunu eğitimden önce yapıp doğrular. İnternetsiz makine için: `loss.dino.repo_dir` (yerel dinov2 klonu) ve `loss.dino.weights_path` (yerel `dinov2_vits14_pretrain.pth`) ayarlayın. Bu proje geliştirilirken indirme test edilemedi (ağ yoktu); smoke testte `random_conv` kullanıldı.

Aşamalar (`scripts/`): `01_prepare_data` → `02_train_segmenter` (temiz; `--noisy` ile gürültülü) → `03_train_denoiser --mode pixel|task|dino|dino_nosobel` → `04_evaluate` → `05_summarize` → `06_qualitative`. Smoke için başa `00_make_synthetic` eklenir.

## Proposal ↔ kod eşlemesi

| Proposal | Kod |
|---|---|
| Rician gürültü, 4 seviye (%3–12), gerçek+sanal kanala Gauss | [noise.py](taskdenoise/noise.py), `noise.levels` |
| Temiz görüntülerle eğitilmiş, **dondurulmuş** U-Net segmenter | [models.py](taskdenoise/models.py), `02_train_segmenter.py` → `runs/seg_clean` |
| Denoising yok | `none` |
| NLM, BM3D, anisotropik difüzyon | [classical.py](taskdenoise/classical.py) |
| Pixel-loss U-Net denoiser | `03_train_denoiser.py --mode pixel` (`unet_pixel`) |
| Etiketli task-aware denoiser | `--mode task`: L1 + dondurulmuş segmenterden Dice/BCE (`task_aware`) |
| **Önerilen** etiketsiz denoiser: Sobel kenar ağırlıklı DINOv2 özellik kaybı | `--mode dino`: [SobelDinoLoss](taskdenoise/losses.py) (`dino_free`) |
| Gürültülü veriyle eğitilmiş segmentasyon | `02_train_segmenter.py --noisy` (`seg_noisy`) |
| (ek) Ablation: Sobel ağırlığı gerçekten gerekli mi? | `--mode dino_nosobel` (`dino_nosobel`, sobel_alpha = 0) |
| (ek) "Etiketli kadar iyi" iddiası için eşdeğerlik testi | TOST, `05_summarize.py` → `equivalence.md` (`eval.equivalence`) |
| PSNR/SSIM, Dice, HD95, tümör hacim hatası | [metrics.py](taskdenoise/metrics.py) |
| Frekans analizi | Hata spektrumu (radyal, Parseval: bantların toplamı = MSE) → `freq_mse_low/mid/high`, `error_spectrum.png` |
| Hasta düzeyinde split | [data.py](taskdenoise/data.py) → `splits.json` |

`dino_free` eğitiminde **hiçbir segmentasyon etiketi kullanılmaz**; Sobel ağırlıkları yalnızca temiz görüntüden hesaplanır: `w = 1 + α·sobel(temiz)`; kayıp, yama özellikleri arasında `w` ağırlıklı (1 − kosinüs) + küçük bir L1 kararlılık terimidir.

## Çıktılar (`results/`)

Görselleştirme ve yorumlama için [analysis.ipynb](analysis.ipynb) (örnek veri, gürültü seviyeleri, tablolar, eğriler, PSNR–Dice korelasyonu, dağılımlar, frekans analizi, yan yana niteliksel karşılaştırma, istatistiksel karar). Smoke sonuçlarıyla denemek için: `CONFIG=configs/smoke.yaml jupyter lab analysis.ipynb`.

- `verdict.md`: `dino_free` diğer yöntemlerden daha mı iyi? (Wilcoxon, Holm düzeltmeli; `dino_nosobel` ablation dahil)
- `equivalence.md`: `dino_free`, `task_aware` ile eşdeğer mi? (TOST, hasta başına, %90 GA). **Marjlar** (`eval.equivalence.margins`: Dice ±0.01, HD95 ±1 mm, hacim hatası ±5 puan, sınır MAE ±0.01) varsayılandır; klinik/akademik gerekçenize göre değiştirin. Marj sonuçtan önce belirlenmelidir.
- `results.csv`: hasta × seviye × yöntem tüm metrikler
- `summary_tables.md`, `summary_by_level.csv`, `summary_overall.csv`
- `stats_dino_free_vs_others.csv`: eşleştirilmiş Wilcoxon (Dice, HD95)
- `quality_vs_segmentation.csv`: PSNR/SSIM ↔ Dice Spearman korelasyonu (Amaç 1)
- `figures/`: Dice/HD95/PSNR–gürültü eğrileri, PSNR–Dice saçılımı, hata spektrumu, sınır keskinliği, niteliksel örnek
- Ek sınır metrikleri: `boundary_mae`, `boundary_grad_ratio` (tümör sınır bandında hata ve kenar keskinliği)

## Tasarım kararları / varsayımlar

- **2D dilim tabanlı**, 4 MR modalitesi (FLAIR, T1w, T1gd, T2w) kanal olarak; segmentasyon **whole tumor** (etiket > 0, ikili). Metrikler dilimler yığılarak **3D** hesaplanır (HD95 1 mm izotropik varsayımıyla; boş tahminde hacim köşegeni verilir).
- Normalizasyon: modalite başına beyin içi %99.5 persentil → [0,1]; sigma bu ölçeğe göre ("maks. yoğunluğun %'si").
- Klasik filtrelere gerçek sigma verilir (oracle) ve Rician → Gauss yaklaşımı yapılır.
- DINOv2 `torch.hub` ile indirilir (`facebookresearch/dinov2`). İnternetsiz makinede `loss.dino.weights_path` ile yerel `.pth` verin. `backbone: random_conv` yalnızca smoke test içindir, **DINOv2 değildir**.
- nnU-Net ve MONAI yerine kendi PyTorch U-Net'i kullanıldı (proposal materyalinde geçse de, ağır bağımlılık olmadan dondurulmuş segmenter sabit tutulur). İsterseniz segmenter nnU-Net ile değiştirilebilir (`build_segmenter`).
- Sentetik veri yalnızca kod doğrulaması içindir; ondan çıkan sayılar bilimsel sonuç değildir.
- Süre: BM3D tam çözünürlükte en yavaş adımdır. `classical.n_jobs`, `eval.slice_stride` ve `eval.max_test_patients` ile azaltın.
