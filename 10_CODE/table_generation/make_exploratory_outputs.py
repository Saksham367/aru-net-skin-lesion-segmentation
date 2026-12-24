"""Table and figure for the exploratory analyses of Paper 06 (added 2026-10-16; see evaluation/exploratory_extra.py).
tableE_explore.tex  per configuration: single-run and 2-seed-ensemble Dice/HD95, post-processed Dice/HD95, area error,
                    area-ratio limits of agreement, QC AUROC
figE3_area          predicted vs expert lesion area and Bland-Altman plot (attention U-Net, seed-averaged areas)
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE)
sys.path.insert(0, CODE); sys.path.insert(0, os.path.join(CODE, "evaluation")); sys.path.insert(0, os.path.join(CODE, "figure_generation"))
from common import CONFIGS, DERIVED, FIGURES, IMG, PAPER_DIR, RAW_RESULTS, SEEDS, STATS, VERIFIED  # noqa: E402
from evaluate import upsample  # noqa: E402
import pubstyle  # noqa: E402

OUT = os.path.join(PAPER_DIR, "07_TABLES", "FINAL"); NL = " \\\\\n"


def table():
    E = pd.read_csv(os.path.join(STATS, "exploratory_ensemble.csv")).set_index("ensemble")
    P = pd.read_csv(os.path.join(STATS, "exploratory_postproc.csv")).groupby("config")[["dice", "hd95", "dice_pp", "hd95_pp"]].mean()
    A = pd.read_csv(os.path.join(STATS, "exploratory_area.csv")).set_index("config")
    Q = pd.read_csv(os.path.join(STATS, "exploratory_qc.csv")).set_index("config")
    body = ("\\begin{tabular}{@{}lcccccccc@{}}\n\\toprule\n & \\multicolumn{2}{c}{Single run} & \\multicolumn{2}{c}{2-seed ensemble} & "
            "\\multicolumn{2}{c}{Post-processed} & Area error & QC \\\\\n"
            "Model & Dice & HD95 & Dice & HD95 & Dice & HD95 & median (LoA) & AUROC" + NL + "\\midrule\n")
    for c in CONFIGS:
        e = E.loc[f"{c} (2 seeds)"]
        body += (f"{c[0]} & {P.loc[c, 'dice']:.3f} & {P.loc[c, 'hd95']:.1f} & {e.dice:.3f} & {e.hd95:.1f} & {P.loc[c, 'dice_pp']:.3f} & "
                 f"{P.loc[c, 'hd95_pp']:.1f} & {100 * A.loc[c, 'median_abs_rel_err']:.1f}\\% ({A.loc[c, 'ratio_loa_low']:.2f}--{A.loc[c, 'ratio_loa_high']:.2f}) & "
                 f"{Q.loc[c, 'auroc_uncertain']:.2f}" + NL)
    a = E.loc["all 12 runs"]
    body += f"\\midrule\nAll 12 runs & -- & -- & {a.dice:.3f} & {a.hd95:.1f} & -- & -- & -- & --" + NL + "\\bottomrule\n\\end{tabular}\n"
    open(os.path.join(OUT, "tableE_explore.tex"), "w", encoding="utf-8").write(body)


def figure(cfg="C_attunet"):
    T = np.load(os.path.join(DERIVED, f"test{IMG}.npz")); GT = np.load(os.path.join(DERIVED, "test_masks.npz")); names = T["name"]
    thr = pd.read_csv(os.path.join(VERIFIED, "thresholds.csv")).set_index(["config", "seed"]).threshold
    true = np.array([(GT[n] > 0).mean() for n in names]); pred = np.zeros(len(names))
    for s in SEEDS:
        R = np.load(os.path.join(RAW_RESULTS, f"{cfg}__seed{s}.npz"))["P_test_clean"]
        pred += np.array([(upsample(R[i], GT[n].shape) >= thr[(cfg, s)]).mean() for i, n in enumerate(names)]) / len(SEEDS)
    pubstyle.apply(); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.0))
    ax[0].loglog(true, pred, "o", ms=2.5, alpha=0.6, color=pubstyle.SERIES[0]); lim = [min(true.min(), pred[pred > 0].min()) * 0.8, 1.05]
    ax[0].plot(lim, lim, color=pubstyle.INK2, lw=0.8); ax[0].set_xlabel("Expert lesion area fraction"); ax[0].set_ylabel("Predicted lesion area fraction")
    lr = np.log2(np.maximum(pred, 1e-6) / true); mn = (np.log2(np.maximum(pred, 1e-6)) + np.log2(true)) / 2; b = lr.mean(); sd = lr.std(ddof=1)
    ax[1].plot(mn, lr, "o", ms=2.5, alpha=0.6, color=pubstyle.SERIES[0])
    for y, ls in [(b, "-"), (b - 1.96 * sd, "--"), (b + 1.96 * sd, "--")]:
        ax[1].axhline(y, color=pubstyle.INK2, lw=0.8, ls=ls)
    ax[1].set_xlabel("Mean log$_2$ area fraction"); ax[1].set_ylabel("log$_2$(predicted / expert area)")
    ax[1].set_ylim(-3, 3); n_out = int((np.abs(lr) > 3).sum())
    ax[1].text(0.02, 0.03, f"bias {2 ** b:.2f}x; 95% LoA {2 ** (b - 1.96 * sd):.2f}x to {2 ** (b + 1.96 * sd):.2f}x" + (f"\n{n_out} image(s) outside axis" if n_out else ""),
               transform=ax[1].transAxes, va="bottom", fontsize=6.5, color=pubstyle.INK2)
    fig.tight_layout(); pubstyle.save(fig, os.path.join(FIGURES, "RESULTS"), "figE3_area")


if __name__ == "__main__":
    table(); figure(); print("ok")
