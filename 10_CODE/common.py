"""Shared paths and constants for Paper 06 (component ablation of an attention residual U-Net, ARU-Net, for skin
lesion segmentation on ISIC 2016 Part 1)."""
import os
import random

import numpy as np

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
PAPER_DIR = os.path.dirname(CODE_DIR)
WORKSPACE = os.path.dirname(PAPER_DIR)
ISIC_DIR = os.path.join(WORKSPACE, "_PUBLIC_DATA_CACHE", "isic2016")
DERIVED = os.path.join(PAPER_DIR, "04_EXPERIMENTS", "DERIVED_DATA")
MODELS_DIR = os.path.join(PAPER_DIR, "04_EXPERIMENTS", "MODELS")
RAW_RESULTS = os.path.join(PAPER_DIR, "05_RESULTS", "RAW_RESULTS")
VERIFIED = os.path.join(PAPER_DIR, "05_RESULTS", "VERIFIED_RESULTS")
STATS = os.path.join(PAPER_DIR, "05_RESULTS", "STATISTICS")
TABLES = os.path.join(PAPER_DIR, "05_RESULTS", "TABLES")
FIGURES = os.path.join(PAPER_DIR, "06_FIGURES")
for _d in (DERIVED, MODELS_DIR, RAW_RESULTS, VERIFIED, STATS, TABLES):
    os.makedirs(_d, exist_ok=True)

IMG = 192           # network input (square resize); metrics are computed at the stored mask resolution
SEEDS = [0, 1]
# ablation ladder of the source draft (A-F)
CONFIGS = {
    "A_unet":      dict(res_enc=False, res_dec=False, attn=False, loss="bce_dice"),
    "B_resunet":   dict(res_enc=True,  res_dec=True,  attn=False, loss="bce_dice"),
    "C_attunet":   dict(res_enc=False, res_dec=False, attn=True,  loss="bce_dice"),
    "D_arunet":    dict(res_enc=True,  res_dec=False, attn=True,  loss="bce_dice"),
    "E_arunet_rd": dict(res_enc=True,  res_dec=True,  attn=True,  loss="bce_dice"),
    "F_arunet_fd": dict(res_enc=True,  res_dec=True,  attn=True,  loss="focal_dice"),
}
LABEL = {"A_unet": "A U-Net", "B_resunet": "B Residual U-Net", "C_attunet": "C Attention U-Net", "D_arunet": "D ARU-Net",
         "E_arunet_rd": "E ARU-Net + residual decoder", "F_arunet_fd": "F E + Focal-Dice loss"}


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def device():
    import torch
    return torch.device("xpu") if hasattr(torch, "xpu") and torch.xpu.is_available() else torch.device("cpu")
