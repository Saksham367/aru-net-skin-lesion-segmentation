# Research Audit — Paper 06 (ARU-Net)

Source: `7_ARU_Net_Research_Paper.docx` (about 7,900 words). Audited 2026-10-08.

| Draft claim | Status | Decision |
|---|---|---|
| ARU-Net accuracy 96.55 %, Dice 89.54 %; U-Net Dice about 82 %; 31.0 M → 34.5 M parameters; 55.2 → 65.2 GFLOPs | The draft itself labels these "reported/target values". No data, split or code | **Not used**; re-measured |
| Psoriasis/eczema lesion segmentation | No public psoriasis/eczema dataset with pixel masks was available. The draft itself states that dermoscopic datasets "should not be relabeled as psoriasis/eczema" | **Re-scoped:** the final paper studies skin-lesion segmentation on ISIC 2016 dermoscopy and says so in the title. Transfer to inflammatory dermatoses is discussed as future work only |
| Ablation ladder A–F, Focal-Dice loss, boundary metrics, Wilcoxon tests, robustness, patient-level split | Sound | **Implemented** |
| Lesion-area estimation, longitudinal monitoring, PASI/EASI integration | Requires disease-specific data | Not tested; discussed |
| References | Partly generic | Verified set (28/28) |
