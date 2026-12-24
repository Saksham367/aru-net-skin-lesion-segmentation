[Date]

Editor-in-Chief
*Medical & Biological Engineering & Computing*

Dear Editor,

We submit our manuscript, **"Which components of an attention residual U-Net matter for skin-lesion segmentation? A controlled ablation on ISIC 2016 with boundary metrics, robustness and lesion-size analysis"**, for consideration as an original article.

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
