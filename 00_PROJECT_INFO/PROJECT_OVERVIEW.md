# Project Overview — Paper 06

**Working title:** Which components of an attention residual U-Net matter for skin-lesion segmentation? A controlled ablation on ISIC 2016 with boundary metrics, robustness and lesion-size analysis.

**Source draft:** `7_ARU_Net_Research_Paper.docx` (about 7,900 words). Its title was "Automated psoriasis and eczema skin lesion segmentation using a modified ARU-Net"; it had no data, code or masks.

**What was done here**
1. Built the ISIC 2016 Part 1 dataset: 900 training images (720 training and 180 validation, split by near-duplicate group) and 379 official test images with expert masks. 3 train–test duplicates were found and reported.
2. Implemented the draft's ablation ladder A–F:
   - U-Net; residual U-Net; attention U-Net;
   - ARU-Net (residual encoder + attention gates);
   - ARU-Net with a residual decoder;
   - the same with a Focal-Dice loss.
   All models share one recipe and are trained with 2 seeds on an Intel Arc GPU.
3. Evaluated at stored mask resolution: Dice, IoU, precision, recall, specificity, HD95 and ASSD. Thresholds were selected on validation data. Paired tests with Holm correction; robustness to 7 perturbations; lesion-size and contrast subgroups; parameters and CPU latency.
