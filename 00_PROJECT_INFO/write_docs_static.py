"""Write the static project, audit and journal documents of Paper 06 (run from the paper folder)."""
import os

docs = {
"00_PROJECT_INFO/PROJECT_OVERVIEW.md": """# Project Overview — Paper 06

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
""",
"00_PROJECT_INFO/STUDY_TYPE.md": "# Study type — Paper 06\nOriginal research; methodological ablation study on a public benchmark (ISIC 2016 Part 1; CC-BY-NC). No human participants were involved and no new data were collected.\n",
"00_PROJECT_INFO/RESEARCH_QUESTIONS.md": """# Research questions — Paper 06
- RQ1: Do residual blocks, attention gates, a residual decoder or a Focal-Dice loss improve Dice and boundary accuracy over a plain U-Net trained with the same recipe?
- RQ2: Is any gain robust to acquisition perturbations and consistent across lesion sizes and contrasts?
- RQ3: What do the components cost in parameters and CPU latency?
""",
"00_PROJECT_INFO/HYPOTHESES.md": """# Hypotheses — Paper 06 (from the draft; fixed before training)
- H1 (draft): ARU-Net (D) has a higher Dice than U-Net (A). The draft reported 89.54 % vs about 82 %, unverified.
- H2: Each component (residual B, attention C) contributes. The full model with Focal-Dice loss (F) is best.
- H3: Gains are largest for small or low-contrast lesions.
- Primary metric: per-image Dice on the official test set, at the validation-selected threshold. Secondary: IoU, HD95, ASSD.
- Pre-specified contrasts (paired Wilcoxon, Holm): B−A, C−A, D−A, E−D, F−E, F−A.
""",
"00_PROJECT_INFO/RESEARCH_OBJECTIVES.md": "# Objectives — Paper 06\nQuantify each component's contribution to segmentation accuracy, boundary accuracy, robustness and cost under one training recipe on a public benchmark with an official held-out test set.\n",
"00_PROJECT_INFO/CONTRIBUTIONS.md": "# Contributions — Paper 06\n1. A controlled, multi-seed ablation of the ARU-Net components on an official held-out test set.\n2. Boundary metrics (HD95, ASSD) and threshold selection on validation data only.\n3. Robustness, lesion-size and contrast analyses.\n4. Open code and per-image results.\n",
"00_PROJECT_INFO/AUTHOR_INFORMATION.md": "# Author information — Paper 06\nPending author input: names, affiliations, ORCID, corresponding author, CRediT roles, funding, competing interests.\n",
"01_RESEARCH_AUDIT/RESEARCH_AUDIT.md": """# Research Audit — Paper 06 (ARU-Net)

Source: `7_ARU_Net_Research_Paper.docx` (about 7,900 words). Audited 2026-10-08.

| Draft claim | Status | Decision |
|---|---|---|
| ARU-Net accuracy 96.55 %, Dice 89.54 %; U-Net Dice about 82 %; 31.0 M → 34.5 M parameters; 55.2 → 65.2 GFLOPs | The draft itself labels these "reported/target values". No data, split or code | **Not used**; re-measured |
| Psoriasis/eczema lesion segmentation | No public psoriasis/eczema dataset with pixel masks was available. The draft itself states that dermoscopic datasets "should not be relabeled as psoriasis/eczema" | **Re-scoped:** the final paper studies skin-lesion segmentation on ISIC 2016 dermoscopy and says so in the title. Transfer to inflammatory dermatoses is discussed as future work only |
| Ablation ladder A–F, Focal-Dice loss, boundary metrics, Wilcoxon tests, robustness, patient-level split | Sound | **Implemented** |
| Lesion-area estimation, longitudinal monitoring, PASI/EASI integration | Requires disease-specific data | Not tested; discussed |
| References | Partly generic | Verified set (28/28) |
""",
"01_RESEARCH_AUDIT/DATA_AUDIT.md": """# Data Audit — Paper 06
- **ISIC 2016 Part 1** (Gutman et al. 2016): 900 training and 379 test dermoscopic images, each with a binary lesion mask; licence CC BY-NC.
- Cached images have their longer side at 512 px (masks resized with nearest-neighbour interpolation).
- **Near-duplicates:**
  - The common 64-bit dHash (Hamming ≤ 4) flags 322 train–test pairs. This is spurious: dermoscopy images share a central lesion and a dark vignette.
  - With a 256-bit dHash (≤ 10) and a pixel-correlation check, only **3 true train–test duplicates** remain (correlation 1.0): ISIC_0000280/0000279, 0001184/0001484, 0001385/0001685.
  - Within training there are 2 near-duplicate pairs, which are kept on the same side of the training/validation split.
  - The official split is not changed; a sensitivity analysis excludes the 3 duplicated test images.
- **Test-set lesion area fraction:** median 0.235 (IQR 0.114–0.390).
""",
"03_JOURNAL/JOURNAL_SELECTION.md": """# Journal Selection — Paper 06

**Selected: Medical & Biological Engineering & Computing** (Springer; journal of the International Federation for Medical and Biological Engineering). Indexed in SCIE and Scopus.

| Check | Result (2026-10-08) |
|---|---|
| Indexing | SCIE-indexed, with a Journal Impact Factor |
| Scope fit | Medical image analysis methods and their evaluation |
| Legitimacy | Long-standing society journal (Springer) |
| Distinct from the other papers | Yes: 01 JBI; 02 Front Med; 03 JIIM; 04 SRT; 05 CMPB; 07 Wireless Networks; 08 Comput Commun; 09 Telecommun Syst |

Verify the current submission guidelines at submission (word limits, structured abstract).
""",
"03_JOURNAL/JOURNAL_REQUIREMENTS.md": """# MBEC requirements (to verify at submission)
| Item | Requirement as understood | Manuscript |
|---|---|---|
| Article type | Original article | yes |
| Abstract | 100–250 words | see QC report |
| Keywords | 3–6 | 6 |
| Template | Springer Nature LaTeX (sn-jnl) accepted | sn-jnl |
| Statements | Declarations section (funding, competing interests, ethics, data/code availability, author contributions) | included |
""",
"03_JOURNAL/BACKUP_JOURNALS.md": "# Backup journals — Paper 06\n1. Biomedical Signal Processing and Control (Elsevier, SCIE)\n2. Computers in Biology and Medicine (Elsevier, SCIE)\n3. Journal of Imaging Informatics in Medicine (Springer, SCIE). Already used for Paper 03, so avoid if possible.\n",
"03_JOURNAL/SUBMISSION_STRATEGY.md": "# Submission strategy — Paper 06\nPresent the work as a controlled ablation with honest component effects and an explicit dermoscopy scope. Do not claim psoriasis/eczema results.\n",
}

if __name__ == "__main__":
    for p, t in docs.items():
        os.makedirs(os.path.dirname(p), exist_ok=True)
        open(p, "w", encoding="utf-8").write(t)
    print("wrote", len(docs))
