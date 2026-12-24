"""LaTeX tables for Paper 06 generated from 05_RESULTS (no hand-typed result numbers).
table2_metrics   test metrics per configuration (Dice, IoU, precision, recall, HD95, ASSD; mean, 95% CI) + params/latency
table3_contrasts pre-specified contrasts (Dice, IoU, HD95)
tableS1_nodup    test metrics without the 3 duplicated test images
tableS2_robust   Dice under perturbations
tableS3_subgroup Dice and HD95 by size and contrast tertile
tableS4_thresh   selected thresholds and validation Dice per seed
"""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
from common import CONFIGS, LABEL, PAPER_DIR, STATS, VERIFIED

OUT = os.path.join(PAPER_DIR, "07_TABLES", "FINAL"); os.makedirs(OUT, exist_ok=True)
CF = list(CONFIGS); NL = " \\\\\n"


def w(name, body):
    open(os.path.join(OUT, name), "w", encoding="utf-8").write(body)


def sg(x, d):
    """Signed number; no negative zero; LaTeX minus."""
    t = f"{x:+.{d}f}"
    if float(t) == 0:
        return f"{0:.{d}f}"
    return t.replace("-", "$-$")


def head(cols, spec, size="\\footnotesize"):
    return f"{size}\n\\begin{{tabular*}}{{\\textwidth}}{{@{{\\extracolsep\\fill}}{spec}@{{}}}}\n\\toprule\n" + " & ".join(cols) + NL + "\\midrule\n"


def tail(note):
    return "\\bottomrule\n\\end{tabular*}\n\n\\smallskip\n{\\footnotesize " + note + "\\par}\n"


SHORT = dict(A_unet="A U-Net", B_resunet="B Res. U-Net", C_attunet="C Att. U-Net", D_arunet="D ARU-Net", E_arunet_rd="E ARU-Net+RD",
             F_arunet_fd="F E+Focal-Dice")   # full names in Table 1
MAIN_METS = [("dice", "Dice", 3), ("iou", "IoU", 3), ("hd95", "HD95 (px)", 1)]
OTHER_METS = [("precision", "Precision", 3), ("recall", "Recall", 3), ("specificity", "Specificity", 3), ("assd", "ASSD (px)", 1)]


def metrics_table(subset, name, note, mets=MAIN_METS, with_cost=True):
    t = pd.read_csv(os.path.join(VERIFIED, "test_metrics.csv")).query("subset == @subset")
    cost = pd.read_csv(os.path.join(STATS, "cost.csv")).set_index("config") if with_cost and os.path.exists(os.path.join(STATS, "cost.csv")) else None
    cols = ["Model"] + [m[1] for m in mets] + (["Params (M)", "GMAC", "CPU ms"] if cost is not None else [])
    body = head(cols, "l" + "c" * (len(cols) - 1), "\\scriptsize\n\\setlength{\\tabcolsep}{3pt}")
    for c in CF:
        g = t[t.config == c].set_index("metric")
        if g.empty:
            continue
        est = [f"{g.loc[m, 'mean']:.{d}f}" for m, _, d in mets]; ci = [f"({g.loc[m, 'ci_low']:.{d}f}--{g.loc[m, 'ci_high']:.{d}f})" for m, _, d in mets]
        extra = [f"{cost.loc[c, 'params_M']:.2f}", f"{cost.loc[c, 'gmacs']:.2f}", f"{cost.loc[c, 'median_ms']:.0f}"] if cost is not None else []
        body += SHORT[c] + " & " + " & ".join(est + extra) + NL + " & " + " & ".join(ci + [""] * len(extra)) + NL
    n = int(t.n_images.iloc[0])
    w(name, body + tail(note.format(n=n)))


def t3():
    c = pd.read_csv(os.path.join(STATS, "contrasts.csv"))
    lab = {"B-A": "B $-$ A (residual blocks)", "C-A": "C $-$ A (attention gates)", "D-A": "D $-$ A (ARU-Net)", "E-D": "E $-$ D (residual decoder)",
           "F-E": "F $-$ E (Focal-Dice loss)", "F-A": "F $-$ A (full model)"}
    mets = [("dice", "$\\Delta$ Dice", 3), ("iou", "$\\Delta$ IoU", 3), ("hd95", "$\\Delta$ HD95 (px)", 1)]
    body = head(["Contrast"] + [m[1] for m in mets], "l" + "c" * len(mets), "\\scriptsize")
    for cid in ["B-A", "C-A", "D-A", "E-D", "F-E", "F-A"]:
        est, ci, pv = [], [], []
        for m, _, d in mets:
            x = c[(c.contrast == cid) & (c.metric == m)].iloc[0]
            est.append(sg(x.delta, d) + ("$^{*}$" if x.p_holm < 0.05 else ""))
            ci.append(f"({sg(x.ci_low, d)} to {sg(x.ci_high, d)})"); pv.append(f"$p_\\mathrm{{H}}$ {x.p_holm:.3f}")
        name, comp = lab[cid].split(" (")
        body += name + " & " + " & ".join(est) + NL + "(" + comp + " & " + " & ".join(ci) + NL + " & " + " & ".join(pv) + NL + "\\addlinespace\n"
    w("table3_contrasts.tex", body + tail("Mean paired per-image difference on the official test set (seed-averaged); 95\\% bootstrap CI (2,000 resamples); "
                                          "$p_\\mathrm{H}$, two-sided Wilcoxon signed-rank test, Holm-adjusted over the six contrasts within each metric; "
                                          "$^{*}p_\\mathrm{H}<0.05$. Negative $\\Delta$HD95 is better."))


def s2():
    rb = pd.read_csv(os.path.join(VERIFIED, "robustness.csv"))
    perts = ["clean", "blur1", "blur2", "jpeg30", "jpeg10", "dark0.7", "bright1.3", "lowres112"]
    hdr = ["clean", "blur 1", "blur 2", "JPEG 30", "JPEG 10", "dark 0.7", "bright 1.3", "112 px"]
    body = head(["Model"] + hdr, "l" + "c" * len(perts), "\\scriptsize")
    for c in CF:
        body += LABEL[c] + " & " + " & ".join(f"{rb[(rb.config == c) & (rb.pert == p)].dice.item():.3f}" for p in perts) + NL
    w("tableS2_robust.tex", body + tail("Mean Dice on the official test set (seed-averaged) with perturbations applied to the test images at inference."))


def s3():
    s = pd.read_csv(os.path.join(VERIFIED, "subgroups.csv"))
    lv = [("size_tertile", "small"), ("size_tertile", "medium"), ("size_tertile", "large"), ("contrast_tertile", "low"), ("contrast_tertile", "medium"), ("contrast_tertile", "high")]
    hdr = ["size: small", "medium", "large", "contrast: low", "medium", "high"]
    body = head(["Model", "Metric"] + hdr, "ll" + "c" * len(lv), "\\scriptsize")
    for c in CF:
        for i, (m, ml, d) in enumerate([("dice", "Dice", 3), ("hd95", "HD95", 1)]):
            body += (f"{LABEL[c] if i == 0 else ''} & {ml} & " + " & ".join(f"{s[(s.config == c) & (s.variable == v) & (s.level == l)][m].item():.{d}f}" for v, l in lv) + NL)
    n = s[(s.config == CF[0]) & (s.variable == "size_tertile")].n.tolist()
    w("tableS3_subgroup.tex", body + tail(f"Tertiles of the ground-truth lesion area fraction and of the lesion--skin lightness contrast (CIE $L^*$) of the test images "
                                          f"(n per tertile: {', '.join(map(str, n))})."))


def s4():
    t = pd.read_csv(os.path.join(VERIFIED, "thresholds.csv"))
    body = head(["Model", "Seed", "Threshold", "Validation Dice"], "lccc")
    for c in CF:
        for _, r in t[t.config == c].iterrows():
            body += f"{LABEL[c]} & {int(r.seed)} & {r.threshold:.2f} & {r.val_dice:.4f}" + NL
    w("tableS4_thresh.tex", body + tail("Threshold maximising mean validation Dice over 0.30--0.70 (step 0.05); computed at network resolution."))


if __name__ == "__main__":
    metrics_table("all", "table2_metrics.tex", "Official ISIC 2016 test set ({n} images); per-image metrics at stored resolution, averaged over two seeds; "
                  "95\\% image-bootstrap CI (second row). HD95 in pixels of the stored masks (longer side 512). GMAC and CPU ms (median of 50 runs; "
                  "PyTorch fp32, batch 1, 4 threads) for one $192\\times192$ input. Res., residual; Att., attention; RD, residual decoder (Table 1).")
    metrics_table("no_duplicates", "tableS1_nodup.tex", "As Table 2, excluding the 3 test images that duplicate training images ({n} images).", with_cost=False)
    metrics_table("all", "tableS5_other.tex", "Official ISIC 2016 test set ({n} images); per-image metrics at stored resolution, averaged over two seeds; "
                  "95\\% image-bootstrap CI (second row). ASSD in pixels of the stored masks (longer side 512).", mets=OTHER_METS, with_cost=False)
    for f in (t3, s2, s3, s4):
        f()
    print("ok")
