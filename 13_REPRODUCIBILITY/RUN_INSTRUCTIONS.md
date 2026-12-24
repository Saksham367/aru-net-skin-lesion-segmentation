# Run Instructions — Paper 06 (from `10_CODE/`)

Environments (Python 3.14.3, Windows 11):
- **main** (`requirements.txt`, CPU): dataset, evaluation, cost, figures, tables.
- **xpu** (`requirements_xpu.txt`): training.

1. **Data.** Download ISIC 2016 Part 1 (training and test images with ground truth) from the ISIC Archive into `_PUBLIC_DATA_CACHE/isic2016/` (the cached copy stores images with the longer side at 512 px).
2. **Dataset:** `python preprocessing/build_dataset.py`. This writes the 192 px arrays, the test masks at stored resolution, the duplicate audit, and the size and contrast descriptors.
3. **Training (xpu):** for each configuration A_unet … F_arunet_fd and seed in {0, 1}, run `python experiments/train.py --config <cfg> --seed <s>` (add `--save_weights` for seed 0). The workspace orchestrator `_TOOLS/orchestrate_p04_p05_p06.ps1` runs all 12 jobs.
4. **Evaluation:** `python evaluation/evaluate.py` (per-image metrics, contrasts, robustness, subgroups).
5. **Cost:** `python evaluation/cost.py`, on an otherwise idle machine. It waits while any `_TOOLS/CPU_BUSY*.lock` exists.
6. **Failure analysis and training summary** (post hoc, descriptive): `python statistics/failure_analysis.py`.
7. **Figures and tables:**
   - `python figure_generation/make_figures.py`
   - `python table_generation/make_tables.py`
8. **Manuscript:** `python ../../_TOOLS/build_manuscript.py .. --csl springer-basic-brackets`.
9. **Supplement** (from the paper folder): `python ../_TOOLS/build_manuscript.py . --latex-dir 11_SUPPLEMENTARY/LATEX --out 11_SUPPLEMENTARY/SUPPLEMENTARY_MATERIAL`.

Hardware used:
- training: integrated Intel Arc GPU (PyTorch XPU), 19–24 min per run, 4.3 h in total;
- latency: Intel Core Ultra 9 185H CPU, 4 threads.

Determinism: GPU training is not bit-exact across runs. Re-running is expected to reproduce the means to within about the seed-to-seed spread reported in the paper (up to 0.006 Dice), not exactly.

Seeds:
- training/validation split: 0;
- training: the run seed (0, 1);
- bootstrap: 2026 (all test images) and 2027 (duplicate-excluded subset).
