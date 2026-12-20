# Image dataset notes (TruthLens AI)

## 1. Source and provenance
- Used: Hugging Face dataset `TheKernel01/Tiny-GenImage` (a mirror, not the official release).
- Its README names this source: Kaggle `yangsangtai/tiny-genimage`. The name and README indicate it is a scaled-down subset of GenImage.
- Chain: GenImage (original) -> Kaggle tiny-genimage -> Hugging Face mirror.
- Downloaded:2026-12-20. Files: 18 Parquet shards, 8.36 GB.
- TO VERIFY: official GenImage repository URL, paper, and the exact terms of use. Not yet checked.

## 2. License
- License tag on the Hugging Face page: cc-by-nc-sa-4.0 (non-commercial, share-alike).
- The mirror's tag does not replace the original GenImage terms. TO VERIFY and paste the original wording here.
- Use in this project: coursework / research only, no commercial use.

## 3. Contents
- 35,000 images: 17,500 real and 17,500 AI-generated.
- Columns: image, label (0 real, 1 fake), generator.
- Generators present: ADM, BigGAN, GLIDE, Midjourney, SD15, VQDM, Wukong (2,500 images each).
- Stable Diffusion 1.4 (SD14) is listed in the README class names but has 0 rows.
- Real images: 17,500. Filenames look like ImageNet names (e.g. n01440764_11602.JPEG). In the first shard, 1,000 real images came from 84 distinct ImageNet class prefixes. The real-image content is therefore probably narrow (hypothesis; class meanings not checked).
- The original train/validation split (28,000 / 7,000) was NOT used.

## 4. Problems found before standardization (first shard, 2,000 rows)
- Real images: 100% JPEG, widths 99-1951 px, varying aspect ratios.
- AI images: 100% PNG, one fixed size per generator: BigGAN 128, ADM/GLIDE/VQDM 256, SD15/Wukong 512, Midjourney 1024. 143 AI images were RGBA; 4 real images were grayscale.
- A depth-4 decision tree using only metadata (size, file size, format, mode; no pixels) scored 1.000 in 5-fold CV. Width and height alone scored 0.972.
- Conclusion: raw accuracy on this data would not prove the model detects AI artifacts.

## 5. Standardization (src/image/standardize.py)
EXIF rotation, convert to RGB, centre-crop to a square, resize to 224x224 (Lanczos), save as JPEG quality 95. The same function must be used for app uploads.
- All 35,000 images converted, 0 failures.
- Duplicates: 2 extra copies (same count by original bytes and by standardized pixels). 0 pixel-identical images carry both labels.
- After standardization, stored file size alone predicts the label with 0.615 accuracy (5-fold CV): the shortcut is reduced but not removed.
- Hypothesis (not tested): the remaining size signal comes from upscaling small images and downscaling large ones.
- Original filenames contain the generator name, so they are kept in metadata only and are never features.

## 6. Split (scripts/make_split.py, seed 42)
- Seen generators (ADM, GLIDE, SD15, VQDM, Wukong) and 12,500 real images: 70/15/15 into train / val / test, each generator split separately.
- Unseen generators (BigGAN, Midjourney) and 5,000 randomly chosen real images: `unseen_test`, used only for the final cross-generator evaluation.
- Pixel-identical copies share a group and stay in one partition (leakage check passed).
- Sizes: train 17,500; val 3,750; test 3,749; unseen_test 10,001.
- The real images in `unseen_test` come from the same distribution as the training real images. Only the AI side is truly unseen.

## 7. Model version image_v1_effb0_frozen
Frozen ImageNet EfficientNet-B0 (1,280 features per image), then Logistic Regression / Random Forest / SVM (RBF), each tuned on val only. Positive class = AI-generated.

| Split | Model | Accuracy | F1 |
|---|---|---|---|
| val | SVM (C=10) | 0.750 | 0.751 |
| val | Logistic Regression (C=0.001) | 0.713 | 0.713 |
| val | Random Forest (no depth limit) | 0.679 | 0.691 |
| test | File-size baseline | 0.585 | 0.472 |
| test | SVM | 0.749 | 0.748 |
| test | Logistic Regression | 0.722 | 0.725 |
| test | Random Forest | 0.681 | 0.691 |
| unseen_test | File-size baseline | 0.669 | 0.625 |
| unseen_test | SVM | 0.699 | 0.678 |
| unseen_test | Logistic Regression | 0.680 | 0.667 |
| unseen_test | Random Forest | 0.648 | 0.646 |

- SVM FP/FN: test 462 real flagged as AI, 479 AI missed; unseen_test 1,172 and 1,834.
- SVM per-generator correct rate on test: GLIDE 0.92, Wukong 0.83, SD15 0.81, ADM 0.59, VQDM 0.57, Real 0.75. On unseen_test: BigGAN 0.62, Midjourney 0.65, Real 0.77.
- The test sets were used once for this evaluation. Any later change to the pipeline is a new version, and its notes must say the test set was already seen.

## 8. Limitations
- Cross-generator accuracy of the best model (0.699) is only 0.03 above the file-size shortcut (0.669); differences of about 0.01 were not tested for significance.
- Real images are small ImageNet JPEGs. Phone photos will differ in content, size and compression; this is tested separately in the real-world phase.
- SVM chose the largest C in its grid (C=10) and Logistic Regression the smallest (C=0.001); better values may exist outside the grid.
- Fixed 224x224 resizing may remove fine artifacts (hypothesis).
- Scripts use hardcoded D:\truthlens_data paths.
- Scores are estimates, not proof.