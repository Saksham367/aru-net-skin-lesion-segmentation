"""Figures for Paper 06 (values read from 05_RESULTS).
fig1_arch        (superseded by Table 1; only generated on request: make_figures.py fig1)
fig2_metrics     Dice, IoU and HD95 per configuration (mean, 95% CI)
fig3_examples    test images with ground truth and predictions of A (U-Net) and the best configuration
                 (best, median and worst images by U-Net Dice; illustrative)
fig4_subgroups   Dice by lesion-size and contrast tertile; Dice under perturbations
figS1_training   validation Dice per epoch (all runs)
"""
import glob
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import pubstyle as ps
from common import CONFIGS, DERIVED, FIGURES, IMG, LABEL, RAW_RESULTS, VERIFIED

ps.apply()
CF = list(CONFIGS)
COL = {c: ps.SERIES[i] for i, c in enumerate(CF)}
MARK = dict(zip(CF, ["o", "s", "^", "D", "v", "P"]))
PERT = {"clean": "clean", "blur1": "blur r=1", "blur2": "blur r=2", "jpeg30": "JPEG q30", "jpeg10": "JPEG q10", "dark0.7": "dark ×0.7",
        "bright1.3": "bright ×1.3", "lowres112": "112 px"}


def fig1():
    fig, ax = plt.subplots(figsize=(7.2, 2.6)); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    rows = [("A", "U-Net", "plain", "plain", "--", "BCE + Dice"), ("B", "Residual U-Net", "residual", "residual", "--", "BCE + Dice"),
            ("C", "Attention U-Net", "plain", "plain", "yes", "BCE + Dice"), ("D", "ARU-Net", "residual", "plain", "yes", "BCE + Dice"),
            ("E", "ARU-Net + res. decoder", "residual", "residual", "yes", "BCE + Dice"), ("F", "E + Focal-Dice", "residual", "residual", "yes", "Focal + Dice")]
    hdr = ["", "Model", "Encoder blocks", "Decoder blocks", "Attention gates", "Loss"]; xs = [0.03, 0.16, 0.42, 0.58, 0.74, 0.9]
    for x, h in zip(xs, hdr):
        ax.text(x, 0.92, h, fontsize=7.5, weight="bold", ha="center" if x > 0.1 else "left")
    for i, r in enumerate(rows):
        y = 0.78 - i * 0.13
        ax.add_patch(plt.Rectangle((0.0, y - 0.055), 1.0, 0.11, color=COL[CF[i]], alpha=0.10, lw=0))
        for x, t in zip(xs, r):
            ax.text(x, y, t, fontsize=7.2, ha="center" if x > 0.1 else "left", va="center", weight="bold" if x < 0.1 else "normal")
    ps.save(fig, os.path.join(FIGURES, "ARCHITECTURE"), "fig1_arch")


def fig2():
    t = pd.read_csv(os.path.join(VERIFIED, "test_metrics.csv")).query("subset == 'all'")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6))
    for ax, (m, lab) in zip(axes, [("dice", "Dice"), ("iou", "IoU"), ("hd95", "HD95 (pixels; lower is better)")]):
        for i, c in enumerate(CF):
            x = t[(t.config == c) & (t.metric == m)]
            if x.empty:
                continue
            x = x.iloc[0]
            ax.errorbar(i, x["mean"], yerr=[[x["mean"] - x.ci_low], [x.ci_high - x["mean"]]], fmt=MARK[c], color=COL[c], ms=5, capsize=2)
        ax.set_xticks(range(len(CF))); ax.set_xticklabels([c[0] for c in CF]); ax.set_title(lab, fontsize=8, loc="left")
    fig.tight_layout(); ps.save(fig, os.path.join(FIGURES, "RESULTS"), "fig2_metrics")


def fig3():
    X = pd.read_csv(os.path.join(VERIFIED, "per_image.csv.gz"))
    A = X.groupby(["config", "name"]).dice.mean().unstack(0)
    A0 = X[X.seed == 0].set_index(["config", "name"]).dice.unstack(0)   # seed-0 Dice, matching the drawn contours
    best_cfg = A.mean().idxmax()
    order = A["A_unet"].sort_values()
    picks = [order.index[-1], order.index[len(order) // 2], order.index[0]]
    T = np.load(os.path.join(DERIVED, f"test{IMG}.npz")); names = list(T["name"])
    imgs = np.load(os.path.join(DERIVED, "test_images.npz")); gts = np.load(os.path.join(DERIVED, "test_masks.npz"))
    P = {c: np.load(os.path.join(RAW_RESULTS, f"{c}__seed0.npz"))["P_test_clean"] for c in ["A_unet", best_cfg]}
    thr = pd.read_csv(os.path.join(VERIFIED, "thresholds.csv")).query("seed == 0").set_index("config").threshold
    fig, axes = plt.subplots(3, 3, figsize=(6.2, 5.6))
    for r, n in enumerate(picks):
        im = imgs[n]; gt = gts[n] > 0; i = names.index(n)
        for c_, (ax, title) in enumerate(zip(axes[r], ["image + ground truth", LABEL["A_unet"], LABEL[best_cfg]])):
            ax.imshow(im); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            ax.contour(gt, levels=[0.5], colors=["#ffffff"], linewidths=1.0)
            if c_ > 0:
                cfg = "A_unet" if c_ == 1 else best_cfg
                pr = np.asarray(Image.fromarray(P[cfg][i]).resize((gt.shape[1], gt.shape[0]), Image.BILINEAR)) / 255 >= thr[cfg]
                ax.contour(pr, levels=[0.5], colors=[ps.SERIES[1]], linewidths=1.0)
                ax.set_xlabel(f"Dice {A0.loc[n, cfg]:.3f}", fontsize=6.8)
            if r == 0:
                ax.set_title(title, fontsize=7.2)
    fig.text(0.5, 0.005, "white: ground truth; orange: prediction (seed 0). Rows: best, median and worst test image for U-Net (two-seed mean Dice).", ha="center", fontsize=6.5, color=ps.INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1)); ps.save(fig, os.path.join(FIGURES, "RESULTS"), "fig3_examples")


def fig4():
    s = pd.read_csv(os.path.join(VERIFIED, "subgroups.csv")); rb = pd.read_csv(os.path.join(VERIFIED, "robustness.csv"))
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), gridspec_kw=dict(width_ratios=[1, 1, 1.6]))
    for ax, (var, levels, lab) in zip(axes[:2], [("size_tertile", ["small", "medium", "large"], "lesion size tertile"),
                                                   ("contrast_tertile", ["low", "medium", "high"], "lesion contrast tertile")]):
        for c in CF:
            d = s[(s.variable == var) & (s.config == c)].set_index("level").reindex(levels)
            ax.plot(range(3), d.dice, "-", marker=MARK[c], color=COL[c], ms=3.5, lw=1.1, label=c[0])
        ax.set_xticks(range(3)); ax.set_xticklabels(levels, fontsize=7); ax.set_xlabel(lab, fontsize=7); ax.set_title("Dice", fontsize=8, loc="left")
    perts = list(PERT)
    for c in CF:
        d = rb[rb.config == c].set_index("pert").reindex(perts)
        axes[2].plot(range(len(perts)), d.dice, "-", marker=MARK[c], color=COL[c], ms=3.5, lw=1.1, label=LABEL[c])
    axes[2].set_xticks(range(len(perts))); axes[2].set_xticklabels([PERT[p] for p in perts], rotation=35, ha="right", fontsize=6.5)
    axes[2].set_title("Dice under perturbations", fontsize=8, loc="left")
    h, l = axes[2].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=6.6, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.13, 1, 1)); ps.save(fig, os.path.join(FIGURES, "RESULTS"), "fig4_subgroups")


def figS1():
    fig, axes = plt.subplots(1, 6, figsize=(7.2, 1.9), sharey=True)
    for ax, c in zip(axes, CF):
        for f in sorted(glob.glob(os.path.join(RAW_RESULTS, f"{c}__seed*_meta.json"))):
            h = json.load(open(f))["history"]
            ax.plot([x["epoch"] for x in h], [x["val_dice"] for x in h], lw=0.9, color=COL[c])
        ax.set_title(c[0], fontsize=8); ax.set_xlabel("epoch", fontsize=6.5)
    axes[0].set_ylabel("validation Dice", fontsize=7)
    fig.tight_layout(); ps.save(fig, os.path.join(FIGURES, "SUPPLEMENTARY"), "figS1_training")


if __name__ == "__main__":
    fns = dict(fig1=fig1, fig2=fig2, fig3=fig3, fig4=fig4, figS1=figS1)
    for k in sys.argv[1:] or ["fig2", "fig3", "fig4", "figS1"]:   # fig1 superseded by Table 1
        fns[k](); print("ok", k)
