"""results.csv -> özet tablolar, istatistik testleri ve şekiller."""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from taskdenoise.common import load_config

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/default.yaml")
a = ap.parse_args()
cfg = load_config(a.config)
out = Path(cfg["paths"]["results_dir"])
df = pd.read_csv(out / "results.csv")
fig_dir = out / "figures"
fig_dir.mkdir(exist_ok=True)

METRICS = ["psnr", "ssim", "dice", "hd95", "vol_err_abs_pct", "boundary_mae", "boundary_grad_ratio",
           "freq_mse_low", "freq_mse_mid", "freq_mse_high"]
order = [m for m in cfg["eval"]["methods"] if m in set(df.method)]

# 1) yöntem x seviye tablosu (ortalama ± std)
g = df.groupby(["method", "level"])[METRICS].agg(["mean", "std"])
g.to_csv(out / "summary_by_level.csv")
overall = df[df.method != "clean"].groupby("method")[METRICS].mean().reindex([m for m in order if m != "clean"])
overall.to_csv(out / "summary_overall.csv")
with open(out / "summary_tables.md", "w") as f:
    for lvl, d in df.groupby("level"):
        t = d.groupby("method")[["psnr", "ssim", "dice", "hd95", "vol_err_abs_pct"]].agg(["mean", "std"]).reindex(order)
        f.write(f"\n### Gürültü seviyesi {lvl:.2f}\n\n| yöntem | PSNR | SSIM | Dice | HD95 | |Hacim hatası| % |\n|---|---|---|---|---|---|\n")
        for m, r in t.iterrows():
            f.write(f"| {m} | " + " | ".join(f"{r[(k, 'mean')]:.3f} ± {r[(k, 'std')]:.3f}" for k in
                                             ["psnr", "ssim", "dice", "hd95", "vol_err_abs_pct"]) + " |\n")

# 2) eşleştirilmiş Wilcoxon: dino_free vs diğerleri (hasta x seviye üzerinden Dice)
rows = []
piv = df.pivot_table(index=["pid", "level"], columns="method",
                     values=["dice", "hd95", "vol_err_abs_pct", "boundary_mae", "psnr", "ssim"])
HIGHER_BETTER = {"dice": True, "hd95": False, "vol_err_abs_pct": False, "boundary_mae": False,
                 "psnr": True, "ssim": True}
if "dino_free" in order:
    for other in order:
        if other in ("dino_free", "clean"):
            continue
        for met in HIGHER_BETTER:
            x, y = piv[(met, "dino_free")], piv[(met, other)]
            ok = x.notna() & y.notna()
            diff = (x - y)[ok]
            p = wilcoxon(x[ok], y[ok]).pvalue if len(diff) > 1 and (diff != 0).any() else np.nan
            rows.append({"metric": met, "dino_free_minus": other, "mean_diff": diff.mean(), "wilcoxon_p": p, "n": int(ok.sum())})
stats = pd.DataFrame(rows)
if len(stats):
    # Holm düzeltmesi (metrik başına, karşılaştırılan yöntemler arasında)
    stats["p_holm"] = np.nan
    for met, idx in stats.groupby("metric").groups.items():
        p = stats.loc[idx, "wilcoxon_p"]
        valid = p.dropna().sort_values()
        m, run = len(valid), 0.0
        for rank, (i, pv) in enumerate(valid.items()):
            run = max(run, min(1.0, (m - rank) * pv))
            stats.loc[i, "p_holm"] = run
    def verdict(r):
        if np.isnan(r.p_holm) or r.p_holm >= 0.05:
            return "fark yok (n.s.)"
        return "dino_free daha iyi" if (r.mean_diff > 0) == HIGHER_BETTER[r.metric] else "dino_free daha kötü"
    stats["verdict"] = stats.apply(verdict, axis=1)
stats.to_csv(out / "stats_dino_free_vs_others.csv", index=False)

# Karar özeti: önerilen yöntem diğerlerinden daha iyi mi?
with open(out / "verdict.md", "w") as f:
    f.write("# dino_free (önerilen) vs diğer yöntemler\n\n"
            "Eşleştirilmiş (hasta × seviye) Wilcoxon, Holm düzeltmeli p. Fark = dino_free − diğer.\n")
    for other, d in stats.groupby("dino_free_minus", sort=False):
        f.write(f"\n## vs {other}\n\n| metrik | fark | p (Holm) | sonuç |\n|---|---|---|---|\n")
        for _, r in d.iterrows():
            f.write(f"| {r.metric} | {r.mean_diff:+.4f} | {r.p_holm:.3g} | {r.verdict} |\n")
if len(stats):
    print((out / "verdict.md").read_text())

# Amaç 2: dino_free, etiketli referansla pratikte eşdeğer mi? Hasta başına (seviyeler ortalanmış) eşleştirilmiş TOST.
eq_cfg = cfg["eval"].get("equivalence")
if eq_cfg and "dino_free" in order and eq_cfg["reference"] in order:
    from scipy.stats import t as tdist
    ref = eq_cfg["reference"]
    per = df[df.method.isin(["dino_free", ref])].groupby(["pid", "method"])[list(eq_cfg["margins"])].mean().unstack()
    eq_rows = []
    for met, delta in eq_cfg["margins"].items():
        diff = (per[(met, "dino_free")] - per[(met, ref)]).dropna()
        n, mean = len(diff), diff.mean()
        se = diff.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
        if n > 1 and se > 0:
            p = max(1 - tdist.cdf((mean + delta) / se, n - 1), tdist.cdf((mean - delta) / se, n - 1))
            half = tdist.ppf(0.95, n - 1) * se
        else:
            p, half = np.nan, np.nan
        eq_rows.append({"metric": met, "margin": delta, "mean_diff": mean, "ci90_low": mean - half,
                        "ci90_high": mean + half, "tost_p": p, "n_patients": n,
                        "equivalent": bool(p < 0.05) if not np.isnan(p) else False})
    eq = pd.DataFrame(eq_rows)
    eq.to_csv(out / "equivalence_tost.csv", index=False)
    with open(out / "equivalence.md", "w") as f:
        f.write(f"# Eşdeğerlik (TOST): dino_free vs {ref}\n\n"
                f"H0: |fark| ≥ marj. p < 0.05 ve %90 GA marj içinde ise dino_free, {ref} ile eşdeğer sayılır "
                "(fark = dino_free − referans, hasta başına seviyeler ortalanmış).\n\n"
                "| metrik | marj | fark | %90 GA | p | n | eşdeğer? |\n|---|---|---|---|---|---|---|\n")
        for _, r in eq.iterrows():
            f.write(f"| {r.metric} | ±{r.margin} | {r.mean_diff:+.4f} | [{r.ci90_low:+.4f}, {r.ci90_high:+.4f}] | "
                    f"{r.tost_p:.3g} | {r.n_patients} | {'evet' if r.equivalent else 'hayır'} |\n")
    print((out / "equivalence.md").read_text())

# 3) Amaç 1: görüntü kalitesi segmentasyonu öngörüyor mu?
d = df[~df.method.isin(["clean", "seg_noisy"])]
res = {}
for lvl, dd in d.groupby("level"):
    r, p = spearmanr(dd.psnr, dd.dice)
    res[f"level_{lvl}"] = {"spearman_psnr_dice": r, "p": p}
r_all, p_all = spearmanr(d.psnr, d.dice)
res["all"] = {"spearman_psnr_dice": r_all, "p": p_all}
r_ssim, p_ssim = spearmanr(d.ssim, d.dice)
res["all_ssim"] = {"spearman_ssim_dice": r_ssim, "p": p_ssim}
pd.DataFrame(res).T.to_csv(out / "quality_vs_segmentation.csv")

# --- şekiller ---
def lineplot(metric, ylabel, fname):
    plt.figure(figsize=(5, 4))
    for m in order:
        s = df[df.method == m].groupby("level")[metric].mean()
        plt.plot(s.index * 100, s.values, marker="o", label=m, ls="--" if m == "clean" else "-")
    plt.xlabel("Rician gürültü (%)"); plt.ylabel(ylabel); plt.grid(alpha=.3); plt.legend(fontsize=7)
    plt.tight_layout(); plt.savefig(fig_dir / fname, dpi=150); plt.close()

lineplot("dice", "Dice (whole tumor)", "dice_vs_noise.png")
lineplot("hd95", "HD95 (mm)", "hd95_vs_noise.png")
lineplot("psnr", "PSNR (dB)", "psnr_vs_noise.png")
lineplot("boundary_grad_ratio", "Sınır gradyan oranı (1=korunmuş)", "boundary_sharpness.png")

plt.figure(figsize=(5, 4))
for m in order:
    if m in ("clean", "seg_noisy"):
        continue
    s = df[df.method == m].groupby("level")[["psnr", "dice"]].mean()
    plt.scatter(s.psnr, s.dice, label=m)
plt.xlabel("PSNR (dB)"); plt.ylabel("Dice"); plt.title(f"Spearman ρ={r_all:.2f}")
plt.grid(alpha=.3); plt.legend(fontsize=7); plt.tight_layout()
plt.savefig(fig_dir / "psnr_vs_dice.png", dpi=150); plt.close()

spec_file = out / "error_spectra.npz"
if spec_file.exists():
    spec = np.load(spec_file)
    lvls = sorted(df.level.unique())
    fig, axs = plt.subplots(1, len(lvls), figsize=(4 * len(lvls), 3.6), sharey=True)
    for ax, lvl in zip(np.atleast_1d(axs), lvls):
        for m in order:
            k = f"{m}__{lvl}"
            if m in ("clean", "seg_noisy") or k not in spec:
                continue
            ax.semilogy(np.linspace(0, 1, len(spec[k]), endpoint=False), spec[k], label=m)
        ax.set_title(f"σ={lvl:.2f}"); ax.set_xlabel("Normalize frekans (Nyquist=1)"); ax.grid(alpha=.3)
    np.atleast_1d(axs)[0].set_ylabel("Hata güç spektrumu"); np.atleast_1d(axs)[-1].legend(fontsize=6)
    plt.tight_layout(); plt.savefig(fig_dir / "error_spectrum.png", dpi=150); plt.close()

print(overall.round(3).to_string())
print("\nGörüntü kalitesi vs Dice:\n", pd.DataFrame(res).T.round(3))
print("\nçıktılar:", out)
