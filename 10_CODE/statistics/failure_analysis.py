"""Descriptive (post hoc) failure analysis and training summary for Paper 06.

Per configuration (seed-averaged per-image metrics): median Dice, number of images with Dice < 0.5 and < 0.8.
Agreement of failures: images with Dice < 0.5 in all six configurations; correlation of per-image Dice across configs.
Training: best epoch, epochs run and training time per run (from the run metadata).
Outputs: 05_RESULTS/STATISTICS/failures.csv, failure_overlap.json, training_summary.csv
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import CONFIGS, DERIVED, RAW_RESULTS, STATS, VERIFIED

X = pd.read_csv(os.path.join(VERIFIED, "per_image.csv.gz"))
A = X.groupby(["config", "name"]).dice.mean().unstack(0)[list(CONFIGS)]
meta = pd.read_csv(os.path.join(DERIVED, "meta_test.csv")).set_index("name").loc[A.index]
rows = []
for c in CONFIGS:
    d = A[c]
    rows.append(dict(config=c, median_dice=d.median(), q1=d.quantile(.25), q3=d.quantile(.75), n_lt05=int((d < .5).sum()), n_lt08=int((d < .8).sum())))
pd.DataFrame(rows).to_csv(os.path.join(STATS, "failures.csv"), index=False)
fail_all = A.index[(A < .5).all(axis=1)].tolist(); fail_any = A.index[(A < .5).any(axis=1)].tolist()
corr = A.corr(method="spearman").values[np.triu_indices(len(CONFIGS), 1)]
low = A.mean(axis=1) < .5
ov = dict(n_fail_all=len(fail_all), n_fail_any=len(fail_any), fail_all=fail_all,
          spearman_min=float(corr.min()), spearman_max=float(corr.max()),
          failing_area_frac_median=float(meta.area_frac[low].median()), all_area_frac_median=float(meta.area_frac.median()),
          failing_contrast_median=float(meta.contrast_L[low].median()), all_contrast_median=float(meta.contrast_L.median()))
json.dump(ov, open(os.path.join(STATS, "failure_overlap.json"), "w"), indent=1)
tr = []
for f in sorted(glob.glob(os.path.join(RAW_RESULTS, "*_meta.json"))):
    m = json.load(open(f))
    tr.append(dict(config=m["config"], seed=m["seed"], best_epoch=m["best_epoch"], epochs_run=len(m["history"]),
                   train_minutes=m["train_seconds"] / 60, val_dice=m["val_dice"]))
pd.DataFrame(tr).to_csv(os.path.join(STATS, "training_summary.csv"), index=False)
print(pd.DataFrame(rows).round(3).to_string()); print({k: v for k, v in ov.items()}); print(pd.DataFrame(tr).round(2).to_string())
