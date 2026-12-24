# Data Audit — Paper 06
- **ISIC 2016 Part 1** (Gutman et al. 2016): 900 training and 379 test dermoscopic images, each with a binary lesion mask; licence CC BY-NC.
- Cached images have their longer side at 512 px (masks resized with nearest-neighbour interpolation).
- **Near-duplicates:**
  - The common 64-bit dHash (Hamming ≤ 4) flags 322 train–test pairs. This is spurious: dermoscopy images share a central lesion and a dark vignette.
  - With a 256-bit dHash (≤ 10) and a pixel-correlation check, only **3 true train–test duplicates** remain (correlation 1.0): ISIC_0000280/0000279, 0001184/0001484, 0001385/0001685.
  - Within training there are 2 near-duplicate pairs, which are kept on the same side of the training/validation split.
  - The official split is not changed; a sensitivity analysis excludes the 3 duplicated test images.
- **Test-set lesion area fraction:** median 0.235 (IQR 0.114–0.390).
