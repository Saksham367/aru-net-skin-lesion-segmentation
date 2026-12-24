"""Evaluation for Paper 06 (ISIC 2016 Part 1, official test set, 379 images).

Threshold: for each configuration and seed, the binarisation threshold t in {0.30, 0.35, ..., 0.70} maximising mean
validation Dice (at network resolution) is selected; test images are never used for any choice.
Test metrics per image at the stored mask resolution (probability map resized bilinearly, then thresholded):
  Dice, IoU (Jaccard), precision, recall (sensitivity), specificity, pixel accuracy, HD95 and ASSD (pixels; symmetric
  surface distances via Euclidean distance transforms; images with an empty prediction get HD95/ASSD = image
  diagonal). Per-image values are averaged over the two seeds, then over images.
Uncertainty: 95% CI by image bootstrap (B = 2000, seed 2026).
Pre-specified contrasts (paired over images, seed-averaged): B-A, C-A, D-A, E-D, F-E, F-A for Dice, IoU and HD95;
  two-sided Wilcoxon signed-rank test, Holm adjustment within metric; bootstrap CI of the mean difference.
Sensitivity: the same metrics without the 3 test images that duplicate training images (audit.json).
Robustness: Dice under each test-time perturbation. Subgroups: Dice by tertile of lesion area fraction and of
  lesion-skin lightness contrast (test-set tertiles).
Outputs: VERIFIED_RESULTS/per_image.csv.gz, test_metrics.csv, thresholds.csv, robustness.csv, subgroups.csv,
         STATISTICS/contrasts.csv
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage, stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "preprocessing"))
from common import CONFIGS, DERIVED, IMG, RAW_RESULTS, SEEDS, STATS, VERIFIED
from perturb import PERTURBATIONS

THR = np.round(np.arange(0.30, 0.701, 0.05), 2); B = 2000
CONTRASTS = [("B-A", "B_resunet", "A_unet"), ("C-A", "C_attunet", "A_unet"), ("D-A", "D_arunet", "A_unet"),
             ("E-D", "E_arunet_rd", "D_arunet"), ("F-E", "F_arunet_fd", "E_arunet_rd"), ("F-A", "F_arunet_fd", "A_unet")]


def dice_np(P, M, t):
    b = P >= t; m = M > 0; inter = (b & m).sum((1, 2)); s = b.sum((1, 2)) + m.sum((1, 2))
    return np.where(s > 0, 2 * inter / np.maximum(s, 1), 1.0)


def surface(mask):
    return mask & ~ndimage.binary_erosion(mask, border_value=0)


def seg_metrics(pred, gt):
    tp = (pred & gt).sum(); fp = (pred & ~gt).sum(); fn = (~pred & gt).sum(); tn = (~pred & ~gt).sum()
    dice = 2 * tp / max(2 * tp + fp + fn, 1); iou = tp / max(tp + fp + fn, 1)
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1); spec = tn / max(tn + fp, 1); acc = (tp + tn) / gt.size
    diag = float(np.hypot(*gt.shape))
    if pred.sum() == 0 or gt.sum() == 0:
        hd95 = assd = diag
    else:
        sp, sg = surface(pred), surface(gt)
        dg = ndimage.distance_transform_edt(~sg); dp = ndimage.distance_transform_edt(~sp)
        d1 = dg[sp]; d2 = dp[sg]; d = np.concatenate([d1, d2])
        hd95 = float(np.percentile(d, 95)); assd = float(d.mean())
    return dict(dice=dice, iou=iou, precision=prec, recall=rec, specificity=spec, accuracy=acc, hd95=hd95, assd=assd)


def upsample(p8, shape):
    im = Image.fromarray(p8).resize((shape[1], shape[0]), Image.BILINEAR)
    return np.asarray(im, dtype=np.float32) / 255


def holm(ps):
    ps = np.asarray(ps); o = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (len(ps) - r) * ps[i])); adj[i] = run
    return adj


def main():
    D = np.load(os.path.join(DERIVED, f"train{IMG}.npz")); T = np.load(os.path.join(DERIVED, f"test{IMG}.npz"))
    GT = np.load(os.path.join(DERIVED, "test_masks.npz")); names = T["name"]
    meta = pd.read_csv(os.path.join(DERIVED, "meta_test.csv")).set_index("name").loc[names]
    dup = {b for a, b in json.load(open(os.path.join(DERIVED, "audit.json")))["train_test_pairs"]}
    rows, thr_rows, rob = [], [], []
    for cfg in CONFIGS:
        for s in SEEDS:
            f = os.path.join(RAW_RESULTS, f"{cfg}__seed{s}.npz")
            if not os.path.exists(f):
                continue
            R = np.load(f)
            Pv = R["P_val"].astype(np.float32) / 255; Mv = D["M"][R["idx_val"]]
            vd = [dice_np(Pv, Mv, t).mean() for t in THR]; t = float(THR[int(np.argmax(vd))])
            thr_rows.append(dict(config=cfg, seed=s, threshold=t, val_dice=max(vd)))
            for pert in PERTURBATIONS:
                P = R[f"P_test_{pert}"]
                for i, n in enumerate(names):
                    g = GT[n] > 0
                    pred = upsample(P[i], g.shape) >= t
                    if pert == "clean":
                        rows.append(dict(config=cfg, seed=s, name=n, **seg_metrics(pred, g)))
                    else:
                        tp = (pred & g).sum(); den = pred.sum() + g.sum()
                        rob.append(dict(config=cfg, seed=s, pert=pert, name=n, dice=2 * tp / den if den else 1.0))
            print(cfg, s, "threshold", t, flush=True)
    X = pd.DataFrame(rows); X.to_csv(os.path.join(VERIFIED, "per_image.csv.gz"), index=False)
    pd.DataFrame(thr_rows).to_csv(os.path.join(VERIFIED, "thresholds.csv"), index=False)
    A = X.groupby(["config", "name"]).mean(numeric_only=True).drop(columns="seed").reset_index()   # seed-averaged per image
    mets = ["dice", "iou", "precision", "recall", "specificity", "accuracy", "hd95", "assd"]
    rng = np.random.default_rng(2026); N = len(names); boots = [rng.integers(0, N, N) for _ in range(B)]
    out = []
    for subset, keep in [("all", np.ones(N, bool)), ("no_duplicates", ~np.isin(names, list(dup)))]:
        nk = int(keep.sum()); sb = np.random.default_rng(2027).integers(0, nk, (B, nk))   # resamples of this subset
        for cfg in CONFIGS:
            a = A[A.config == cfg].set_index("name").loc[names]
            if a.empty:
                continue
            for m in mets:
                v = a[m].values[keep]; bm = v[sb].mean(1)
                per_seed = X[X.config == cfg].groupby("seed")[m].mean().values
                out.append(dict(subset=subset, config=cfg, metric=m, mean=v.mean(), median=np.median(v), ci_low=np.percentile(bm, 2.5),
                                ci_high=np.percentile(bm, 97.5), sd_seeds=per_seed.std() if len(per_seed) > 1 else np.nan, n_images=int(keep.sum())))
    pd.DataFrame(out).to_csv(os.path.join(VERIFIED, "test_metrics.csv"), index=False)
    con = []
    for m in ["dice", "iou", "hd95"]:
        fam = []
        for cid, a, b in CONTRASTS:
            va = A[A.config == a].set_index("name").loc[names][m].values; vb = A[A.config == b].set_index("name").loc[names][m].values
            d = va - vb; bm = np.array([d[i].mean() for i in boots])
            fam.append(dict(metric=m, contrast=cid, model=a, reference=b, delta=d.mean(), ci_low=np.percentile(bm, 2.5), ci_high=np.percentile(bm, 97.5),
                            better=int((d > 0).sum() if m != "hd95" else (d < 0).sum()), p_raw=stats.wilcoxon(va, vb).pvalue))
        for f, adj in zip(fam, holm([f["p_raw"] for f in fam])):
            f["p_holm"] = adj
        con += fam
    pd.DataFrame(con).to_csv(os.path.join(STATS, "contrasts.csv"), index=False)
    Rb = pd.DataFrame(rob); clean = A[["config", "name", "dice"]].assign(pert="clean")
    rb = pd.concat([Rb.groupby(["config", "pert", "name"]).dice.mean().reset_index(), clean])
    rb.groupby(["config", "pert"]).dice.mean().reset_index().to_csv(os.path.join(VERIFIED, "robustness.csv"), index=False)
    meta["size_tertile"] = pd.qcut(meta.area_frac, 3, labels=["small", "medium", "large"])
    meta["contrast_tertile"] = pd.qcut(meta.contrast_L, 3, labels=["low", "medium", "high"])
    sub = []
    for col in ["size_tertile", "contrast_tertile"]:
        for lvl in meta[col].cat.categories:
            nm = meta.index[meta[col] == lvl]
            for cfg in CONFIGS:
                a = A[(A.config == cfg) & A.name.isin(nm)]
                if len(a):
                    sub.append(dict(variable=col, level=lvl, config=cfg, n=len(a), dice=a.dice.mean(), hd95=a.hd95.mean()))
    pd.DataFrame(sub).to_csv(os.path.join(VERIFIED, "subgroups.csv"), index=False)
    print(pd.DataFrame(out).query("subset=='all' and metric in ['dice','iou','hd95']").pivot(index="config", columns="metric", values="mean").round(4))
    print(pd.DataFrame(con).round(4).to_string())


if __name__ == "__main__":
    main()
