"""Exploratory analyses for Paper 06 (not pre-specified; added 2026-10-16 during manuscript expansion).

All analyses re-use the stored probability maps (05_RESULTS/RAW_RESULTS/*.npz, clean official test set, 379 images)
and the per-run validation-selected thresholds (VERIFIED_RESULTS/thresholds.csv). Metrics are computed at the stored
mask resolution exactly as in evaluate.py (bilinear up-sampling, then thresholding).
  1. Threshold sensitivity: test Dice (seed-averaged) at every threshold 0.30-0.70 vs the validation-selected one.
  2. Ensembling: (a) per configuration, the mean of the two seeds' probability maps; (b) all 12 runs (6 configs x 2
     seeds). Ensembles are thresholded at the mean of the member runs' validation-selected thresholds.
  3. Post-processing: largest connected component + hole filling applied to every single-run prediction.
  4. Lesion-area agreement (the clinical use motivating the draft): predicted vs expert lesion area per image
     (seed-averaged area fraction), relative error, Bland-Altman bias and 95% limits of agreement on the log ratio.
  5. Uncertainty for quality control: per image, the fraction of uncertain pixels (0.2 < p < 0.8) relative to the
     predicted lesion area, and the between-seed Dice; AUROC for flagging images with Dice < 0.8; Spearman rho with Dice.
Outputs: 05_RESULTS/STATISTICS/exploratory_{threshold,ensemble,postproc,area,qc}.csv
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import ndimage, stats
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CONFIGS, DERIVED, IMG, RAW_RESULTS, SEEDS, STATS, VERIFIED
from evaluate import THR, seg_metrics, upsample

T = np.load(os.path.join(DERIVED, f"test{IMG}.npz")); GT = np.load(os.path.join(DERIVED, "test_masks.npz"))
NAMES = T["name"]; THRS = pd.read_csv(os.path.join(VERIFIED, "thresholds.csv")).set_index(["config", "seed"]).threshold


def dice(pred, g):
    den = pred.sum() + g.sum()
    return 2 * (pred & g).sum() / den if den else 1.0


def postprocess(pred):
    lab, n = ndimage.label(pred)
    if n > 1:
        sizes = ndimage.sum(pred, lab, range(1, n + 1)); pred = lab == (1 + int(np.argmax(sizes)))
    return ndimage.binary_fill_holes(pred)


def main():
    # up-sampled probability maps for every run, per image (kept as float16 to bound memory)
    maps = {}
    for cfg in CONFIGS:
        for s in SEEDS:
            R = np.load(os.path.join(RAW_RESULTS, f"{cfg}__seed{s}.npz"))["P_test_clean"]
            maps[(cfg, s)] = [upsample(R[i], GT[n].shape).astype(np.float16) for i, n in enumerate(NAMES)]
        print("loaded", cfg, flush=True)
    gts = [GT[n] > 0 for n in NAMES]

    # 1 threshold sensitivity
    thr = []
    for (cfg, s), M in maps.items():
        for t in THR:
            thr.append(dict(config=cfg, seed=s, threshold=float(t), selected=bool(np.isclose(t, THRS[(cfg, s)])),
                            dice=np.mean([dice(m >= t, g) for m, g in zip(M, gts)])))
    pd.DataFrame(thr).to_csv(os.path.join(STATS, "exploratory_threshold.csv"), index=False)
    print("threshold done", flush=True)

    # 2 ensembles + 3 post-processing (single runs)
    ens, pp, qc, area = [], [], [], []
    members = {f"{cfg} (2 seeds)": [(cfg, s) for s in SEEDS] for cfg in CONFIGS}
    members["all 12 runs"] = list(maps)
    for name, mem in list(members.items()) + [(f"{k[0]} seed{k[1]}", [k]) for k in maps]:
        t = float(np.mean([THRS[k] for k in mem])); rows = []
        for i, g in enumerate(gts):
            p = np.mean([maps[k][i].astype(np.float32) for k in mem], 0) if len(mem) > 1 else maps[mem[0]][i].astype(np.float32)
            pred = p >= t; r = seg_metrics(pred, g); rows.append(r)
            if len(mem) == 1:
                r2 = seg_metrics(postprocess(pred), g)
                pp.append(dict(run=name, config=mem[0][0], seed=mem[0][1], name=NAMES[i], dice=r["dice"], hd95=r["hd95"],
                               dice_pp=r2["dice"], hd95_pp=r2["hd95"], n_components=int(ndimage.label(pred)[1])))
        if len(mem) > 1:
            X = pd.DataFrame(rows)
            ens.append(dict(ensemble=name, n_members=len(mem), threshold=t, dice=X.dice.mean(), iou=X.iou.mean(), hd95=X.hd95.mean(),
                            assd=X.assd.mean(), n_dice_below_05=int((X.dice < 0.5).sum())))
    pd.DataFrame(ens).to_csv(os.path.join(STATS, "exploratory_ensemble.csv"), index=False)
    pd.DataFrame(pp).to_csv(os.path.join(STATS, "exploratory_postproc.csv"), index=False)
    print("ensemble/postproc done", flush=True)

    # 4 area agreement + 5 QC signals (per configuration; seed-averaged where applicable)
    for cfg in CONFIGS:
        for i, g in enumerate(gts):
            fr_true = g.mean(); preds = []; unc = []
            for s in SEEDS:
                m = maps[(cfg, s)][i].astype(np.float32); pr = m >= THRS[(cfg, s)]; preds.append(pr)
                unc.append(((m > 0.2) & (m < 0.8)).sum() / max(pr.sum(), 1))
            fr_pred = np.mean([p.mean() for p in preds]); d = np.mean([dice(p, g) for p in preds])
            area.append(dict(config=cfg, name=NAMES[i], area_true=fr_true, area_pred=fr_pred, dice=d))
            qc.append(dict(config=cfg, name=NAMES[i], dice=d, uncertain_ratio=float(np.mean(unc)), seed_dice=dice(preds[0], preds[1])))
    A = pd.DataFrame(area); Q = pd.DataFrame(qc)
    A["rel_err"] = (A.area_pred - A.area_true) / A.area_true; A["log_ratio"] = np.log(A.area_pred / A.area_true)
    a_rows = []
    for cfg, x in A.groupby("config", sort=False):
        b = x.log_ratio.mean(); sd = x.log_ratio.std(ddof=1)
        a_rows.append(dict(config=cfg, median_rel_err=x.rel_err.median(), median_abs_rel_err=x.rel_err.abs().median(),
                           share_abs_err_gt20=(x.rel_err.abs() > 0.2).mean(), share_over=(x.rel_err > 0).mean(),
                           ratio_bias=np.exp(b), ratio_loa_low=np.exp(b - 1.96 * sd), ratio_loa_high=np.exp(b + 1.96 * sd),
                           spearman_area=stats.spearmanr(x.area_true, x.area_pred)[0], pearson_log_area=np.corrcoef(np.log(x.area_true), np.log(x.area_pred))[0, 1]))
    pd.DataFrame(a_rows).to_csv(os.path.join(STATS, "exploratory_area.csv"), index=False)
    q_rows = []
    for cfg, x in Q.groupby("config", sort=False):
        bad = (x.dice < 0.8).values
        q_rows.append(dict(config=cfg, n_bad=int(bad.sum()), auroc_uncertain=roc_auc_score(bad, x.uncertain_ratio),
                           auroc_seed_disagreement=roc_auc_score(bad, -x.seed_dice), rho_uncertain_dice=stats.spearmanr(x.uncertain_ratio, x.dice)[0],
                           rho_seed_dice=stats.spearmanr(x.seed_dice, x.dice)[0],
                           dice_after_flag10=x.loc[x.uncertain_ratio <= x.uncertain_ratio.quantile(0.9), "dice"].mean(), dice_all=x.dice.mean()))
    pd.DataFrame(q_rows).to_csv(os.path.join(STATS, "exploratory_qc.csv"), index=False)
    pd.set_option("display.width", 250)
    for f in ["ensemble", "area", "qc"]:
        print(pd.read_csv(os.path.join(STATS, f"exploratory_{f}.csv")).round(4).to_string())
    P = pd.DataFrame(pp); print(P.groupby("config")[["dice", "dice_pp", "hd95", "hd95_pp"]].mean().round(4))
    print(P.assign(multi=P.n_components > 1).groupby("config").multi.mean().round(3))
    Tt = pd.DataFrame(thr).groupby(["config", "threshold"]).dice.mean().unstack().round(4); print(Tt.to_string())


if __name__ == "__main__":
    main()
