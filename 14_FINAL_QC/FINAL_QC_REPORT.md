# Final QC Report — Paper 06 (ablation of an attention residual U-Net, ISIC 2016)

Date: 2026-10-09. Target: Medical & Biological Engineering & Computing (Springer; SCIE).

## Build checks
| Item | Result |
|---|---|
| LaTeX (sn-jnl) | 0 errors, 0 undefined references, 0 overfull boxes > 5 pt; 5 cosmetic BibTeX warnings (conference papers without pages) |
| Manuscript PDF | 12 pages; 3 figures, 3 tables |
| Manuscript DOCX | Rendered in Microsoft Word (11 pages); tables, figures and references present |
| Supplement | 3 pages; Tables S1–S5, Fig. S1; 13 data files in `11_SUPPLEMENTARY/DATA/` |
| Abstract | 249–250 words (limit 250), unstructured |
| Keywords | 6 |
| Main text | about 2,200 words (2,211 counted in the DOCX outside the abstract) |
| References | 28, all verified (28/28); all cited |

## Content checks
- All numbers were checked against:
  - `test_metrics.csv`, `contrasts.csv`, `robustness.csv`, `subgroups.csv` and `thresholds.csv`;
  - `cost.csv`, `failures.csv`, `failure_overlap.json` and `training_summary.csv`.
- Corrections made during writing:
  - The seed spread was first described as "of the same size" as the between-model differences. It is now stated exactly: the two U-Net seeds differ by 0.006 Dice, larger than the 0.003 range between the models.
  - The brightening loss range was corrected to 0.020–0.024, because ARU-Net lost 0.020.
  - The worst-image description was corrected after checking the per-image metrics. All models over-segment that image (recall 1.00, precision 0.06); they do not miss the lesion.
  - An unverified claim about inter-annotator variability was removed.
  - The three test images that match training images are called "near-identical copies" (the audit found them by hash and correlation, not as byte-identical files).
- Fig. 3: the Dice labels now show the seed-0 values that match the drawn contours, and the rows are chosen by two-seed mean Dice (stated in the caption).
- The E−D contrast is significant by the rank test, but its bootstrap mean interval includes zero. The text reports this explicitly, and the contrast is not described as an improvement.
- The robustness, subgroup and failure analyses are labelled descriptive. The failure analysis is labelled post hoc.
- The source-draft numbers (Dice 89.5% versus about 82%) appear only as the unverifiable claim being tested.
- Scope: dermoscopic ISIC images only. No psoriasis or eczema claim is made; the limitation is stated in the manuscript and the cover letter.
- An invisible Unicode mark (U+202C) in a Crossref author name broke pdflatex. It was removed, and `_TOOLS/verify_refs.py` now strips such characters.

## Experimental integrity
- The test set was not used for any choice. Thresholds were selected on validation data, and the contrasts were pre-specified before training.
- Latency was measured after training and evaluation had finished, with the workspace CPU lock respected.
- Training was not bit-exact on the GPU; two seeds were used and the seed spread is reported.
- Eleven of the 12 runs reached the 40-epoch cap while validation Dice was still rising slowly. This is disclosed as a limitation.

## Pending author inputs
Authors, affiliations, CRediT, funding, competing interests, repository URL, suggested reviewers.

**QC verdict: PASS** (pending author inputs).


## Expansion (2026-10-16)
- Main text expanded from ~3,450 to ~4,650 words (`_TOOLS/wordcount.py` on FINAL_PAPER_06.docx); PDF 29 pages; 45 references cited.
- Content added: Related-work subsection (ensembles, post-processing, uncertainty); exploratory-method definitions; new section of exploratory analyses (threshold sensitivity; 2-seed and 12-run ensembles; connected-component post-processing; lesion-area agreement with Bland-Altman; uncertainty-based quality control); Discussion restructured into 7 subsections incl. comparison with prior studies, cheaper levers than architecture, implications for area-based severity scoring and recommendations; expanded limitations.
- New analysis code and outputs (exploratory, labelled as such in the text): `10_CODE/evaluation/exploratory_extra.py` -> `05_RESULTS/STATISTICS/exploratory_{threshold,ensemble,postproc,area,qc}.csv`; `10_CODE/table_generation/make_exploratory_outputs.py` -> Table `tableE_explore`, Fig. `figE3_area`.
- Key exploratory numbers: 2-seed ensembling +0.002 to +0.006 Dice (> any component); post-processing HD95 -3.1 to -4.0 px; median area error 10.8-11.2 %, 25-28 % of images > 20 %, LoA 0.52-2.13; QC AUROC 0.85-0.87. Post-processing connectivity corrected to 4-connected (scipy default) while writing.
- References: 5 new (Lakshminarayanan 2017, Kamnitsas 2018, Mehrtash 2020, Jungo 2019, Bland & Altman 1986); all others VERIFIED via Crossref/OpenAlex/DBLP (`02_LITERATURE/.../refs_expansion_verification.md`).
- Rebuild from `15_final_paper/LATEX_src` (`_TOOLS/build_manuscript.py --latex-dir ... --out 15_final_paper/FINAL_PAPER_06`), then `_TOOLS/package_final.py`: 0 errors, 0 undefined references, 0 overfull boxes > 5 pt, 5 cosmetic BibTeX warnings as before (conference papers without pages).
- Non-ASCII author names in `references.bib` converted to LaTeX accents (BibTeX had truncated UTF-8 initials).
- Every number in the new text was checked against the new CSVs. Abstracts unchanged (they summarise the pre-specified results).
- Verdict remains **PASS** (pending author inputs).
