"""Write the submission documents of Paper 06 (Markdown) and convert them to Word with _TOOLS/md_to_docx.py."""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__)); TOOLS = os.path.join(os.path.dirname(os.path.dirname(HERE)), "_TOOLS")
TITLE = ("Which components of an attention residual U-Net matter for skin-lesion segmentation? A controlled ablation on ISIC 2016 "
         "with boundary metrics, robustness and lesion-size analysis")

docs = {
"COVER_LETTER.md": f"""[Date]

Editor-in-Chief
*Medical & Biological Engineering & Computing*

Dear Editor,

We submit our manuscript, **"{TITLE}"**, for consideration as an original article.

Attention gates, residual blocks and focal-type losses are routinely added to U-Net for skin-lesion segmentation. Their reported gains, however, usually come from comparisons with different training recipes, single runs and a single overlap metric. We isolated each component with a six-step ablation ladder from U-Net to a full attention residual U-Net with a Focal-Dice loss. All models used one recipe and two seeds and were evaluated on the official ISIC 2016 test set. The evaluation included:
- validation-only threshold selection;
- overlap and boundary metrics (Dice, IoU, HD95, ASSD);
- six pre-specified paired contrasts with multiplicity correction;
- a near-duplicate audit;
- robustness to acquisition perturbations;
- lesion size and contrast subgroups;
- measured CPU latency.

The main findings are:
- Only attention gates gave a consistent gain, and it was very small (+0.003 Dice).
- Residual blocks, a residual decoder and the Focal-Dice loss gave none.
- The full model matched a plain U-Net while being 18% slower.
- Lesion size and contrast affected accuracy more than ten times as much as any architectural change.

We believe this controlled, reproducible comparison will help readers judge proposed U-Net variants.

**Scope:** the study uses dermoscopic images of pigmented lesions (ISIC 2016). It does not address psoriasis or eczema segmentation, for which no public pixel-annotated data were available to us, and it makes no claims about these diseases.

The manuscript has not been published and is not under consideration elsewhere. Code, per-image results and trained weights will be released. The use of an AI assistant is declared in the manuscript.

Suggested reviewers: [AUTHOR INPUT REQUIRED]

Sincerely,
[Corresponding author name, affiliation, email — AUTHOR INPUT REQUIRED]
""",
"TITLE_PAGE.md": f"""# Title page

**Title:** {TITLE}

**Running title:** Ablation of an attention residual U-Net for skin-lesion segmentation

**Authors:** [Author 1]^1*, [Author 2]^1 — AUTHOR INPUT REQUIRED

^1 [Affiliation, city, country]

\\* Corresponding author: [name, postal address, email, ORCID]
""",
"DATA_AVAILABILITY.md": "# Data availability\nISIC 2016 Part 1 is publicly available from the ISIC Archive (CC BY-NC). The training/validation split, the duplicate audit, per-image metrics for every model and seed, and all result files are in `11_SUPPLEMENTARY/DATA/` and will be deposited at [repository URL to be added].\n",
"CODE_AVAILABILITY.md": "# Code availability\nAll code (`10_CODE/`) and the seed-0 model weights will be released at [repository URL to be added]. Run order: `13_REPRODUCIBILITY/RUN_INSTRUCTIONS.md`.\n",
"SUBMISSION_CHECKLIST.md": """# Submission Checklist — Paper 06 → Medical & Biological Engineering & Computing

| Item | File | Status |
|---|---|---|
| Manuscript PDF / Word | `09_MANUSCRIPT/FINAL_MANUSCRIPT.pdf/.docx` | ready |
| LaTeX source (sn-jnl) | `09_MANUSCRIPT/LATEX/` | ready |
| Figures (PDF/PNG/SVG) | `06_FIGURES/FINAL/` | ready |
| Supplementary material + data | `11_SUPPLEMENTARY/` | ready |
| Cover letter, title page | `12_SUBMISSION/` | **author input** |
| Declarations | in manuscript | **author input** (funding, CRediT, competing interests) |
| Data/code availability | `12_SUBMISSION/` | **repository URL needed** |
| Journal guidelines | `03_JOURNAL/JOURNAL_REQUIREMENTS.md` | verify at submission |
""",
}

if __name__ == "__main__":
    for name, text in docs.items():
        p = os.path.join(HERE, name)
        open(p, "w", encoding="utf-8").write(text)
        if name in ("COVER_LETTER.md", "TITLE_PAGE.md"):
            subprocess.run([sys.executable, os.path.join(TOOLS, "md_to_docx.py"), p, p[:-3] + ".docx"], check=True)
