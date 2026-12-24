"""Study-design and architecture diagrams for Paper 06 (fig1_workflow, fig5_architecture)."""
import os
import sys

import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import FIGURES  # noqa: E402
import pubstyle  # noqa: E402
from pubstyle import arrow, box  # noqa: E402

B = dict(fc="#eef4fc", ec="#2a78d6", fs=6.3); O = dict(fc="#fdf0ea", ec="#eb6834", fs=6.3); G = dict(fc="#e9f7f1", ec="#1baf7a", fs=6.3); N = dict(fc="#f2f1ee", ec="#9a9893", fs=6.3)


def workflow():
    fig, ax = plt.subplots(figsize=(7.2, 3.0)); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    a = box(ax, 0.11, 0.80, 0.20, 0.20, "ISIC 2016 Part 1\n900 training images\n379 official test images", **N)
    b = box(ax, 0.11, 0.40, 0.21, 0.24, "near-duplicate audit\n(256-bit dHash + correlation)\n2 train pairs grouped\n3 train-test copies flagged", **N)
    c = box(ax, 0.33, 0.80, 0.17, 0.20, "train 720 / val 180\n(fixed seed)\nresize 192 x 192", **B)
    d = box(ax, 0.57, 0.80, 0.20, 0.20, "6 models (A-F)\none recipe, 2 seeds\n40 epochs max, early stop\non validation Dice", **B)
    e = box(ax, 0.57, 0.45, 0.20, 0.18, "threshold 0.30-0.70\nselected on validation\nDice only", **B)
    f = box(ax, 0.86, 0.80, 0.21, 0.20, "official test set (379)\nDice, IoU, HD95, ASSD\nat stored resolution", **G)
    g = box(ax, 0.86, 0.45, 0.21, 0.22, "6 pre-specified contrasts\n(Wilcoxon, Holm)\nrobustness (7 perturbations)\nsize / contrast tertiles", **G)
    h = box(ax, 0.57, 0.13, 0.20, 0.16, "post hoc: failures, error\ndecomposition, seeds,\nattention-gate maps", **O)
    k = box(ax, 0.86, 0.13, 0.21, 0.16, "cost: parameters, GMAC,\nCPU latency (4 threads)", **O)
    for p, q in ((a, c), (a, b), (c, d), (d, e), (d, f), (e, f), (f, g), (g, h), (g, k)):
        arrow(ax, p, q)
    pubstyle.save(fig, os.path.join(FIGURES, "WORKFLOW"), "fig1_workflow")


def architecture():
    fig, ax = plt.subplots(figsize=(7.2, 3.4)); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ys = [0.86, 0.68, 0.50, 0.32]; ch = [32, 64, 128, 256]
    enc = [box(ax, 0.10 + 0.05 * i, ys[i], 0.13, 0.10, f"enc {i + 1}\n{ch[i]} ch", **B) for i in range(4)]
    bott = box(ax, 0.40, 0.13, 0.15, 0.10, "bottleneck\n512 ch", **B)
    dec = [box(ax, 0.70 - 0.05 * i, ys[i], 0.13, 0.10, f"dec {i + 1}\n{ch[i]} ch", **B) for i in range(4)]
    gates = [box(ax, 0.40, ys[i], 0.11, 0.08, "AG", **O) for i in range(4)]
    for i in range(3):
        arrow(ax, enc[i], enc[i + 1])
        arrow(ax, dec[i + 1], dec[i])
    arrow(ax, enc[3], bott); arrow(ax, bott, dec[3])
    for i in range(4):
        arrow(ax, enc[i], gates[i]); arrow(ax, gates[i], dec[i])
    out = box(ax, 0.70, 0.98, 0.17, 0.05, "1x1 conv -> mask", **G)
    arrow(ax, dec[0], out)
    box(ax, 0.89, 0.74, 0.21, 0.24, "block types\nplain: (conv-BN-ReLU) x 2\nresidual: conv-BN-ReLU-\nconv-BN + shortcut, ReLU", **N)
    box(ax, 0.89, 0.42, 0.21, 0.26, "attention gate (AG), models C-F\nx' = x * sigmoid(psi(\nReLU(Wx x + Wg g)))\ng = coarser decoder feature", **O)
    box(ax, 0.89, 0.12, 0.21, 0.18, "A plain/plain  B res/res\nC plain+AG  D res enc+AG\nE res/res+AG  F = E + focal", **N)
    pubstyle.save(fig, os.path.join(FIGURES, "ARCHITECTURE"), "fig5_architecture")


if __name__ == "__main__":
    pubstyle.apply(); workflow(); architecture()
