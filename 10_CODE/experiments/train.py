"""Train one ablation configuration (A-F) with one seed on ISIC 2016 Part 1 and export probability maps.

Recipe (identical for all configurations; fixed before training): AdamW (lr 1e-3, weight decay 1e-4), cosine decay
over at most 40 epochs, batch 16, 192 x 192 input, bfloat16 autocast, early stopping on validation Dice at threshold
0.5 (patience 8), best checkpoint. Augmentation (training only): horizontal/vertical flips, 90-degree rotations,
random resized crop (scale 0.75-1), contrast factor in [0.85, 1.15] and brightness offset in
[-0.3, 0.3] (normalised units).
Losses: bce_dice = BCE + soft Dice; focal_dice = 0.5 * focal (gamma 2) + 0.5 * soft Dice.
Exports (uint8 probability x 255, 192 x 192): validation maps; official test maps for clean and perturbed inputs.
Usage: python train.py --config D_arunet --seed 0
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, os.path.join(os.path.dirname(HERE), "preprocessing"))
from common import CONFIGS, DERIVED, IMG, MODELS_DIR, RAW_RESULTS, device, seed_everything
from models import UNetFamily
from perturb import PERTURBATIONS, apply_all

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def to_input(xb, dev):
    return ((torch.as_tensor(xb).permute(0, 3, 1, 2).float().div(255) - MEAN) / STD).to(dev)


def augment(x, m, g):
    xs, ms = [], []
    for i in range(len(x)):
        xi, mi = x[i], m[i]
        s = g.uniform(0.75, 1.0); side = int(round(IMG * np.sqrt(s))); a, b = g.integers(0, IMG - side + 1, 2)
        xi = F.interpolate(xi[None, :, a:a + side, b:b + side], size=IMG, mode="bilinear", align_corners=False)[0]
        mi = F.interpolate(mi[None, :, a:a + side, b:b + side], size=IMG, mode="nearest")[0]
        if g.random() < 0.5: xi, mi = xi.flip(-1), mi.flip(-1)
        if g.random() < 0.5: xi, mi = xi.flip(-2), mi.flip(-2)
        r = int(g.integers(4)); xi, mi = torch.rot90(xi, r, (1, 2)), torch.rot90(mi, r, (1, 2))
        mu = xi.mean(); xi = (xi - mu) * g.uniform(0.85, 1.15) + mu + (g.uniform(0.85, 1.15) - 1) * 2.0   # contrast, brightness (normalised units)
        xs.append(xi); ms.append(mi)
    return torch.stack(xs), torch.stack(ms)


def loss_fn(logit, m, kind):
    p = torch.sigmoid(logit)
    dice = 1 - (2 * (p * m).sum((1, 2, 3)) + 1) / (p.sum((1, 2, 3)) + m.sum((1, 2, 3)) + 1)
    if kind == "bce_dice":
        return F.binary_cross_entropy_with_logits(logit, m) + dice.mean()
    bce = F.binary_cross_entropy_with_logits(logit, m, reduction="none"); pt = torch.exp(-bce)
    return 0.5 * ((1 - pt) ** 2 * bce).mean() + 0.5 * dice.mean()


@torch.no_grad()
def predict(model, X, dev, bs=16):
    model.eval(); out = []
    for i in range(0, len(X), bs):
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16):
            o = model(to_input(X[i:i + bs], dev))
        out.append(torch.sigmoid(o.float())[:, 0].cpu().numpy())
    return np.concatenate(out)


def dice_np(P, M, t=0.5):
    b = P >= t; inter = (b & (M > 0)).sum((1, 2)); s = b.sum((1, 2)) + (M > 0).sum((1, 2))
    return np.where(s > 0, 2 * inter / np.maximum(s, 1), 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=list(CONFIGS), required=True); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--save_weights", action="store_true")
    a = ap.parse_args(); cfg = CONFIGS[a.config]
    seed_everything(a.seed); g = np.random.default_rng(a.seed); dev = device()
    D = np.load(os.path.join(DERIVED, f"train{IMG}.npz")); T = np.load(os.path.join(DERIVED, f"test{IMG}.npz"))
    tr = np.where(D["split"] == "train")[0]; va = np.where(D["split"] == "val")[0]
    X, M = D["X"], D["M"]
    model = UNetFamily(**cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    best, best_state, wait, ep_best, t0, hist = -1, None, 0, 0, time.time(), []
    for ep in range(a.epochs):
        model.train(); perm = g.permutation(tr); tl = 0
        for i in range(0, len(perm), 16):
            b = perm[i:i + 16]
            if len(b) < 2:
                continue
            xb, mb = augment(to_input(X[b], dev), torch.as_tensor(M[b][:, None], dtype=torch.float32, device=dev), g)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16):
                logit = model(xb)
            loss = loss_fn(logit.float(), mb, cfg["loss"])
            opt.zero_grad(); loss.backward(); opt.step(); tl += float(loss) * len(b)
        sched.step()
        vd = float(dice_np(predict(model, X[va], dev), M[va]).mean())
        hist.append(dict(epoch=ep + 1, train_loss=tl / len(perm), val_dice=vd, seconds=round(time.time() - t0, 1))); print(hist[-1], flush=True)
        if vd > best + 1e-4:
            best, wait, ep_best = vd, 0, ep + 1
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= 8:
                break
    model.load_state_dict(best_state); train_s = time.time() - t0
    q = lambda P: np.round(P * 255).astype(np.uint8)
    out = dict(P_val=q(predict(model, X[va], dev)), idx_val=va)
    for pert in PERTURBATIONS:
        Xt = T["X"] if pert == "clean" else apply_all(T["X"], pert)
        out[f"P_test_{pert}"] = q(predict(model, Xt, dev))
    tag = f"{a.config}__seed{a.seed}"
    np.savez_compressed(os.path.join(RAW_RESULTS, tag + ".npz"), **out)
    json.dump(dict(config=a.config, seed=a.seed, **cfg, best_epoch=ep_best, val_dice=best, train_seconds=round(train_s, 1),
                   params=sum(p.numel() for p in model.parameters()), device=str(dev), history=hist),
              open(os.path.join(RAW_RESULTS, tag + "_meta.json"), "w"), indent=1)
    if a.save_weights:
        torch.save({k: v.float().cpu() for k, v in model.state_dict().items()}, os.path.join(MODELS_DIR, tag + ".pt"))
    print("done", tag, f"best epoch {ep_best}", f"val Dice {best:.4f}", f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
