"""Extended error, variability, explainability and code analyses for the final manuscript of Paper 06 (post hoc;
no re-training).

  * error decomposition from the stored per-image metrics (seed-averaged): precision, recall, share of images whose
    error is dominated by over-segmentation (precision < recall) and HD95, by lesion-size tertile
  * seed variability: mean Dice per seed, per-image Spearman correlation between the two seeds
  * attention-gate analysis (seed-0 weights of C and D, CPU): for each of the four gates, the mean attention
    coefficient inside and outside the expert lesion mask and the pixel-level AUROC of the coefficient for the mask
    (mask resized to the gate resolution by area averaging, pixels with mask fraction > 0.5 = lesion); example figure
  * code size (non-blank, non-comment Python lines per module)
Outputs: 05_RESULTS/STATISTICS/extended/*, 06_FIGURES/RESULTS/figE1_*.*, figE2_*.*, 07_TABLES/FINAL/tableE_*.tex
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "experiments")); sys.path.insert(0, os.path.join(HERE, "figure_generation"))
from common import DERIVED, FIGURES, PAPER_DIR, STATS, VERIFIED  # noqa: E402
from models import UNetFamily  # noqa: E402
import pubstyle  # noqa: E402

OUT = os.path.join(STATS, "extended"); os.makedirs(OUT, exist_ok=True)
TAB = os.path.join(PAPER_DIR, "07_TABLES", "FINAL")
MODELS_DIR = os.path.join(PAPER_DIR, "04_EXPERIMENTS", "MODELS")
CFG = ["A_unet", "B_resunet", "C_attunet", "D_arunet", "E_arunet_rd", "F_arunet_fd"]
LET = {c: c[0] for c in CFG}
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
torch.set_num_threads(8)


def code_loc(code_dir):
    loc = []
    for f in sorted(glob.glob(os.path.join(code_dir, "**", "*.py"), recursive=True)):
        n, in_doc = 0, False
        for line in open(f, encoding="utf-8"):
            s = line.strip(); q = s.count('"""') + s.count("'''")
            if q:
                if q % 2:
                    in_doc = not in_doc
                if s.startswith(('"""', "'''")) or in_doc or q % 2:
                    continue
            if in_doc or not s or s.startswith("#"):
                continue
            n += 1
        loc.append(dict(module=os.path.relpath(f, code_dir).replace("\\", "/"), lines=n))
    return pd.DataFrame(loc)


def main():
    PI = pd.read_csv(os.path.join(VERIFIED, "per_image.csv.gz"))
    meta = pd.read_csv(os.path.join(DERIVED, "meta_test.csv")).set_index("name")
    meta["size_t"] = pd.qcut(meta.area_frac, 3, labels=["small", "medium", "large"])
    M = PI.groupby(["config", "name"])[["dice", "precision", "recall", "hd95"]].mean().reset_index().join(meta[["size_t"]], on="name")
    M["overseg"] = (M.precision < M.recall).astype(int)
    dec = M.groupby(["config", "size_t"], observed=True).agg(dice=("dice", "mean"), precision=("precision", "mean"), recall=("recall", "mean"),
                                                             overseg=("overseg", "mean"), hd95=("hd95", "mean"), n=("dice", "size")).reset_index()
    allr = M.groupby("config").agg(dice=("dice", "mean"), precision=("precision", "mean"), recall=("recall", "mean"),
                                   overseg=("overseg", "mean"), hd95=("hd95", "mean"), n=("dice", "size")).reset_index().assign(size_t="all")
    dec = pd.concat([allr, dec]); dec.to_csv(os.path.join(OUT, "error_decomposition.csv"), index=False)

    seeds = []
    for c in CFG:
        a = PI[(PI.config == c) & (PI.seed == 0)].set_index("name").dice; b = PI[(PI.config == c) & (PI.seed == 1)].set_index("name").dice.loc[a.index]
        seeds.append(dict(config=c, dice_seed0=a.mean(), dice_seed1=b.mean(), abs_diff=abs(a.mean() - b.mean()), spearman_seeds=spearmanr(a, b)[0],
                          frac_images_absdiff_gt_005=float((abs(a - b) > 0.05).mean())))
    seeds = pd.DataFrame(seeds); seeds.to_csv(os.path.join(OUT, "seed_variability.csv"), index=False)

    # attention gates
    T = np.load(os.path.join(DERIVED, "test192.npz")); X, names = T["X"], T["name"]
    GT = np.load(os.path.join(DERIVED, "test_masks.npz"))
    G192 = np.stack([np.asarray(Image.fromarray((GT[n] > 0).astype(np.uint8) * 255).resize((192, 192), Image.BILINEAR)) / 255.0 for n in names])
    gate_rows, maps = [], {}
    for c in ["C_attunet", "D_arunet"]:
        m = UNetFamily(res_enc=c.startswith("D"), attn=True)
        sd = torch.load(os.path.join(MODELS_DIR, f"{c}__seed0.pt"), map_location="cpu")
        m.load_state_dict(sd.get("state_dict", sd) if isinstance(sd, dict) else sd); m.eval()
        A = [[] for _ in range(4)]
        with torch.no_grad():
            for i in range(0, len(X), 16):
                m((torch.as_tensor(X[i:i + 16]).permute(0, 3, 1, 2).float().div(255) - MEAN) / STD)
                for lv in range(4):
                    A[lv].append(m.gates[lv].last[:, 0].numpy())
        A = [np.concatenate(a) for a in A]; maps[c] = A
        for lv in range(4):
            r = A[lv].shape[-1]
            g = F.adaptive_avg_pool2d(torch.tensor(G192)[:, None].float(), r)[:, 0].numpy() > 0.5
            a = A[lv]
            inside = np.array([a[j][g[j]].mean() if g[j].any() else np.nan for j in range(len(a))])
            outside = np.array([a[j][~g[j]].mean() if (~g[j]).any() else np.nan for j in range(len(a))])
            sub = np.random.default_rng(0).choice(a.size, min(a.size, 3_000_000), replace=False)
            auc = roc_auc_score(g.ravel()[sub], a.ravel()[sub])
            gate_rows.append(dict(config=c, gate=lv, resolution=r, inside=float(np.nanmean(inside)), outside=float(np.nanmean(outside)),
                                  frac_images_inside_gt_outside=float(np.nanmean(inside > outside)), pixel_auroc=float(auc),
                                  mean=float(a.mean()), sd=float(a.std())))
        print("gates", c, flush=True)
    gates = pd.DataFrame(gate_rows); gates.to_csv(os.path.join(OUT, "attention_gates.csv"), index=False)
    loc = code_loc(HERE); loc.to_csv(os.path.join(OUT, "code_loc.csv"), index=False)
    summary = dict(decomposition=dec.round(4).to_dict(orient="records"), seeds=seeds.round(4).to_dict(orient="records"),
                   gates=gates.round(4).to_dict(orient="records"), code=dict(modules=len(loc), lines=int(loc.lines.sum())))
    json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1, default=str)
    print(dec.round(3).to_string()); print(seeds.round(4).to_string()); print(gates.round(3).to_string()); print(loc)

    # ------------- figures -------------
    pubstyle.apply(); import matplotlib.pyplot as plt
    cols = {c: pubstyle.SERIES[i] for i, c in enumerate(CFG)}
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4))
    for k, (metric, lab) in enumerate((("precision", "Precision"), ("recall", "Recall"), ("overseg", "Share over-segmented"))):
        ax = axes[k]; lv = ["small", "medium", "large"]; x = np.arange(3); w = 0.13
        for i, c in enumerate(CFG):
            d = dec[(dec.config == c) & (dec.size_t != "all")].set_index("size_t").loc[lv]
            ax.bar(x + (i - 2.5) * w, d[metric], w, color=cols[c], label=LET[c])
        ax.set_xticks(x); ax.set_xticklabels(["small", "medium", "large"]); ax.set_title(f"({'abc'[k]}) {lab}", loc="left")
        ax.set_ylim(0.5 if metric != "overseg" else 0, 1.0 if metric != "overseg" else 0.8); ax.set_xlabel("lesion-size tertile")
    axes[0].legend(ncol=3, fontsize=6.5, loc="lower right")
    fig.tight_layout(); pubstyle.save(fig, os.path.join(FIGURES, "RESULTS"), "figE1_error_decomposition")

    d_med = M[M.config == "C_attunet"].set_index("name").dice
    pick = [d_med.sort_values().index[len(d_med) // 2], d_med.sort_values().index[int(len(d_med) * 0.9)], d_med.sort_values().index[int(len(d_med) * 0.15)]]
    idx = [int(np.where(names == p)[0][0]) for p in pick]
    fig, axes = plt.subplots(len(idx), 5, figsize=(7.2, 1.55 * len(idx)))
    for r, j in enumerate(idx):
        axes[r, 0].imshow(X[j]); axes[r, 0].contour(G192[j] > 0.5, levels=[0.5], colors="white", linewidths=0.8)
        for c_, (cfg_, lv) in enumerate([("C_attunet", 1), ("C_attunet", 2), ("D_arunet", 2), ("D_arunet", 3)]):
            a = maps[cfg_][lv][j]
            axes[r, c_ + 1].imshow(a, cmap="viridis", vmin=0, vmax=1)
            if r == 0:
                axes[r, c_ + 1].set_title(f"{LET[cfg_]}: gate {lv + 1} ({a.shape[-1]} px)", fontsize=7.5)
        if r == 0:
            axes[r, 0].set_title("image + mask", fontsize=7.5)
        axes[r, 0].set_ylabel(f"Dice {d_med.loc[names[j]]:.2f}", fontsize=7)
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    fig.tight_layout(); pubstyle.save(fig, os.path.join(FIGURES, "RESULTS"), "figE2_attention_gates")

    # ------------- tables -------------
    L = [r"\begin{tabular}{@{}llcccccc@{}}", r"\toprule", r"Model & Size tertile & $n$ & Dice & Precision & Recall & Over-seg. & HD95 \\", r"\midrule"]
    for c in CFG:
        for t in ["all", "small", "medium", "large"]:
            d = dec[(dec.config == c) & (dec.size_t == t)].iloc[0]
            L.append((f"{LET[c]}" if t == "all" else "") + f" & {t} & {int(d.n)} & {d.dice:.3f} & {d.precision:.3f} & {d.recall:.3f} & {d.overseg:.2f} & {d.hd95:.1f}" + r" \\")
        if c != CFG[-1]:
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(TAB, "tableE_error_decomposition.tex"), "w").write("\n".join(L) + "\n")
    L = [r"\begin{tabular}{@{}lcccccc@{}}", r"\toprule", r"Model & Gate & Resolution & Inside lesion & Outside lesion & Images in $>$ out & Pixel AUROC \\", r"\midrule"]
    for _, r in gates.iterrows():
        L.append(f"{LET[r.config]} & {r.gate + 1} & {r.resolution} & {r.inside:.3f} & {r.outside:.3f} & {r.frac_images_inside_gt_outside:.2f} & {r.pixel_auroc:.3f}" + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(TAB, "tableE_attention.tex"), "w").write("\n".join(L) + "\n")
    L = [r"\begin{tabular}{@{}lccccc@{}}", r"\toprule", r"Model & Dice seed 0 & Dice seed 1 & $|\Delta|$ & Spearman (images) & Images $|\Delta \mathrm{Dice}|>0.05$ \\", r"\midrule"]
    for _, r in seeds.iterrows():
        L.append(f"{LET[r.config]} & {r.dice_seed0:.3f} & {r.dice_seed1:.3f} & {r.abs_diff:.3f} & {r.spearman_seeds:.3f} & {r.frac_images_absdiff_gt_005:.3f}" + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(TAB, "tableE_seeds.tex"), "w").write("\n".join(L) + "\n")
    roles = {"common.py": "paths, constants, device and seeding", "preprocessing/build_dataset.py": "ISIC 2016 arrays, split, near-duplicate audit",
             "preprocessing/perturb.py": "seven acquisition perturbations", "experiments/models.py": "U-Net family: plain/residual blocks, attention gates",
             "experiments/train.py": "training with one recipe; exports probability maps", "evaluation/evaluate.py": "thresholds, overlap and boundary metrics, contrasts, robustness, subgroups",
             "evaluation/cost.py": "parameters, MACs and CPU latency", "statistics/failure_analysis.py": "failure analysis",
             "statistics/extended_analysis.py": "error decomposition, seed variability, attention gates",
             "figure_generation/make_figures.py": "figures", "figure_generation/make_diagrams.py": "workflow and architecture diagrams", "figure_generation/pubstyle.py": "figure style", "table_generation/make_tables.py": "LaTeX tables"}
    L = [r"\begin{tabular}{@{}p{4.9cm}p{6.3cm}r@{}}", r"\toprule", r"Module & Role & Lines \\", r"\midrule"]
    for _, r in loc.iterrows():
        L.append(r"\texttt{" + r["module"].replace("_", r"\_").replace("/", r"/\allowbreak{}") + "} & " + roles.get(r["module"], "") + f" & {r['lines']}" + r" \\")
    L += [r"\midrule", f"Total ({len(loc)} modules) & & {int(loc.lines.sum())}" + r" \\", r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(TAB, "tableE_code.tex"), "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
