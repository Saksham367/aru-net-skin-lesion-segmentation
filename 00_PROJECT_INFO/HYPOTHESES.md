# Hypotheses — Paper 06 (from the draft; fixed before training)
- H1 (draft): ARU-Net (D) has a higher Dice than U-Net (A). The draft reported 89.54 % vs about 82 %, unverified.
- H2: Each component (residual B, attention C) contributes. The full model with Focal-Dice loss (F) is best.
- H3: Gains are largest for small or low-contrast lesions.
- Primary metric: per-image Dice on the official test set, at the validation-selected threshold. Secondary: IoU, HD95, ASSD.
- Pre-specified contrasts (paired Wilcoxon, Holm): B−A, C−A, D−A, E−D, F−E, F−A.
