"""Computational cost of each configuration: parameters, multiply-accumulates (Conv2d, ConvTranspose2d) for one
192 x 192 image, and CPU latency (PyTorch eager fp32, batch 1, 4 threads; median and IQR of 50 runs after 5 warm-up
runs) with the seed-0 weights. Waits while any _TOOLS/CPU_BUSY*.lock exists. Output: 05_RESULTS/STATISTICS/cost.csv
"""
import glob
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, os.path.join(os.path.dirname(HERE), "experiments"))
from common import CONFIGS, IMG, MODELS_DIR, STATS, WORKSPACE
from models import UNetFamily


def macs(m):
    tot = [0]

    def hook(mod, i, o):
        if isinstance(mod, torch.nn.Conv2d):
            tot[0] += o.numel() * (mod.in_channels // mod.groups) * mod.kernel_size[0] * mod.kernel_size[1]
        elif isinstance(mod, torch.nn.ConvTranspose2d):
            tot[0] += i[0].numel() * mod.out_channels * mod.kernel_size[0] * mod.kernel_size[1]
    hs = [x.register_forward_hook(hook) for x in m.modules() if isinstance(x, (torch.nn.Conv2d, torch.nn.ConvTranspose2d))]
    with torch.no_grad():
        m(torch.zeros(1, 3, IMG, IMG))
    for h in hs:
        h.remove()
    return tot[0]


def main():
    while glob.glob(os.path.join(WORKSPACE, "_TOOLS", "CPU_BUSY*.lock")):
        time.sleep(60)
    torch.set_num_threads(4); rows = []
    x = torch.randn(1, 3, IMG, IMG)
    for c, cfg in CONFIGS.items():
        m = UNetFamily(**cfg); w = os.path.join(MODELS_DIR, f"{c}__seed0.pt")
        if os.path.exists(w):
            m.load_state_dict(torch.load(w, map_location="cpu"))
        m.eval(); t = []
        with torch.inference_mode():
            for _ in range(5):
                m(x)
            for _ in range(50):
                t0 = time.perf_counter(); m(x); t.append((time.perf_counter() - t0) * 1000)
        rows.append(dict(config=c, params_M=sum(p.numel() for p in m.parameters()) / 1e6, gmacs=macs(m) / 1e9,
                         median_ms=np.median(t), q1_ms=np.percentile(t, 25), q3_ms=np.percentile(t, 75)))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(STATS, "cost.csv"), index=False)


if __name__ == "__main__":
    main()
