"""Build the ISIC 2016 Part 1 segmentation dataset for Paper 06.

Official split: 900 training images (with masks) and 379 test images (with masks). The official test set is used only
for final evaluation. Training images are split 80/20 into training and validation (seed 0); images that are
near-duplicates of each other (256-bit dHash on a 17 x 16 grey thumbnail, Hamming <= 10) are kept on the same side.
The usual 64-bit dHash with Hamming <= 4 is too permissive for dermoscopy (centred lesion, dark vignette): it matched
322 train-test pairs, of which only 3 were true duplicates (32 x 32 pixel correlation 1.0). Near-duplicates between
the official training and test sets are reported, and the evaluation repeats the analysis without them (the
official split is not altered).
Network arrays: images resized to IMG x IMG (bicubic) and masks to IMG x IMG (nearest) for training/validation.
Test images keep their stored resolution for evaluation (masks binarised at 128); network input is the IMG x IMG
resize, and predictions are resized back (bilinear on probabilities) before thresholding.
Per-image descriptors (for subgroup analysis): lesion area fraction and lesion-skin contrast (difference of mean
CIE-L* lightness outside and inside the mask).
Outputs: DERIVED_DATA/train{IMG}.npz (X, M, name, split), test{IMG}.npz (X, name), test_masks.npz (one array per name),
         test_images.npz (stored-resolution RGB), meta_train.csv, meta_test.csv, audit.json
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image
from skimage.color import rgb2lab

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import DERIVED, IMG, ISIC_DIR


def dhash(im):
    g = np.asarray(im.convert("L").resize((17, 16), Image.BILINEAR), dtype=np.int16)
    return (g[:, 1:] > g[:, :-1]).flatten()


def read(part):
    rows = []
    for f in sorted(glob.glob(os.path.join(ISIC_DIR, f"ISBI2016_ISIC_Part1_{part}_Data", "*.jpg"))):
        n = os.path.basename(f)[:-4]
        m = os.path.join(ISIC_DIR, f"ISBI2016_ISIC_Part1_{part}_GroundTruth", n + "_Segmentation.png")
        im = Image.open(f).convert("RGB"); mk = Image.open(m).convert("L")
        if mk.size != im.size:
            mk = mk.resize(im.size, Image.NEAREST)
        rows.append((n, im, mk))
    return rows


def descriptors(im, mk):
    a = np.asarray(im); m = np.asarray(mk) >= 128
    L = rgb2lab(a)[..., 0]
    return dict(area_frac=float(m.mean()), contrast_L=float(L[~m].mean() - L[m].mean()) if m.any() and (~m).any() else np.nan,
                height=a.shape[0], width=a.shape[1])


def main():
    tr = read("Training"); te = read("Test")
    Htr = np.array([dhash(im) for _, im, _ in tr]); Hte = np.array([dhash(im) for _, im, _ in te])
    # union-find over near-duplicate training images
    parent = list(range(len(tr)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    pairs = 0
    for a in range(len(tr)):
        for b in np.where((Htr[a + 1:] != Htr[a]).sum(-1) <= 10)[0] + a + 1:
            parent[find(a)] = find(b); pairs += 1
    groups = np.array([find(i) for i in range(len(tr))])
    ug = np.unique(groups); rng = np.random.default_rng(0); val_groups = set(rng.choice(ug, int(round(0.2 * len(ug))), replace=False))
    split = np.where(np.isin(groups, list(val_groups)), "val", "train")
    cross = [(tr[i][0], te[j][0]) for j in range(len(te)) for i in np.where((Htr != Hte[j]).sum(-1) <= 10)[0]]
    X = np.stack([np.asarray(im.resize((IMG, IMG), Image.BICUBIC)) for _, im, _ in tr])
    M = np.stack([(np.asarray(mk.resize((IMG, IMG), Image.NEAREST)) >= 128).astype(np.uint8) for _, _, mk in tr])
    np.savez_compressed(os.path.join(DERIVED, f"train{IMG}.npz"), X=X, M=M, name=np.array([n for n, _, _ in tr]), split=split)
    XT = np.stack([np.asarray(im.resize((IMG, IMG), Image.BICUBIC)) for _, im, _ in te])
    np.savez_compressed(os.path.join(DERIVED, f"test{IMG}.npz"), X=XT, name=np.array([n for n, _, _ in te]))
    np.savez_compressed(os.path.join(DERIVED, "test_masks.npz"), **{n: (np.asarray(mk) >= 128).astype(np.uint8) for n, _, mk in te})
    np.savez_compressed(os.path.join(DERIVED, "test_images.npz"), **{n: np.asarray(im) for n, im, _ in te})
    mt = pd.DataFrame([dict(name=n, split=s, **descriptors(im, mk)) for (n, im, mk), s in zip(tr, split)])
    ms = pd.DataFrame([dict(name=n, **descriptors(im, mk)) for n, im, mk in te])
    mt.to_csv(os.path.join(DERIVED, "meta_train.csv"), index=False); ms.to_csv(os.path.join(DERIVED, "meta_test.csv"), index=False)
    audit = dict(train_images=len(tr), test_images=len(te), train_split=int((split == "train").sum()), val_split=int((split == "val").sum()),
                 train_near_duplicate_pairs=pairs, train_groups=int(len(ug)), train_test_near_duplicate_pairs=len(cross),
                 train_test_pairs=cross[:50], test_resolutions=ms.groupby(["width", "height"]).size().astype(int).to_dict().__repr__(),
                 test_area_frac_median=float(ms.area_frac.median()), test_area_frac_iqr=[float(ms.area_frac.quantile(q)) for q in (0.25, 0.75)])
    json.dump(audit, open(os.path.join(DERIVED, "audit.json"), "w"), indent=1, default=str)
    print(json.dumps(audit, indent=1, default=str))


if __name__ == "__main__":
    main()
