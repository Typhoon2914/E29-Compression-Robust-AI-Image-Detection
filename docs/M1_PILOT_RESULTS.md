# M1 pilot results — measured 2026-10-31

## Provenance

These values were reported from a local run by the project team:

```powershell
python src/run_defactify_dct_pilot.py --data-dir DataSet/Defactify
```

The underlying image archives and `results/defactify_pilot/` remain local; **this note is transcribed from terminal output, not an independently audited reproduction**. The data files are not published to GitHub. To reproduce, download the dataset version documented in the repository and execute the same script.

## Data and algorithm

- Dataset: Defactify Image Dataset, **one Parquet shard from each of its predefined train, validation and test splits**.
- Local pilot selection: train 200 real + 200 generated; validation 100+100; test 100+100.
- AI-generated images are sampled approximately equally across Stable Diffusion 2.1, SDXL, Stable Diffusion 3, DALL-E 3, and Midjourney v6.
- Feature representation: grayscale/luminance 8×8 DCT-II, 64 coefficient-summary means, 64 standard deviations, 5 intensity statistics = **133 features**.
- Classifier: `StandardScaler` and class-balanced logistic regression trained on **clean** training images.
- Image size: 128×128, JPEG 4:4:4 recompression (Pillow subsampling=0), fixed model at test time.
- Configured seed: 681; decision threshold: 0.5.
- Exact normalized-caption overlaps across the **downloaded shard splits** are excluded by the pilot script, and sampled normalized image pixel SHA-256 duplicates are checked; these measures are **not** a comprehensive near-duplicate audit.

## Measured metrics

| Split | JPEG quality | Accuracy | Balanced accuracy | ROC-AUC |
| --- | ---: | ---: | ---: | ---: |
| Validation | Clean | 0.695 | 0.695 | 0.767 |
| Validation | 95 | 0.705 | 0.705 | 0.764 |
| Validation | 75 | 0.555 | 0.555 | 0.695 |
| Validation | 50 | 0.535 | 0.535 | 0.670 |
| Validation | 30 | 0.565 | 0.565 | 0.633 |
| Test | Clean | 0.660 | 0.660 | 0.760 |
| Test | 95 | 0.695 | 0.695 | 0.746 |
| Test | 75 | 0.555 | 0.555 | 0.678 |
| Test | 50 | 0.585 | 0.585 | 0.675 |
| Test | 30 | 0.605 | 0.605 | 0.644 |

On the balanced 200-image test pilot, clean accuracy is **66% (132/200)**. The fixed detector scores **60.5% (121/200)** at QF 30, a **5.5 percentage-point** reduction from clean. Test ROC-AUC declines from **0.760 to 0.644** (difference 0.116). Accuracy is **not monotonic** in the JPEG quality factor (e.g., QF 95 is higher than clean); avoid describing it as monotonically decreasing.

## Limitations and next milestones

1. The experiment is a small feasibility pilot, not final benchmark performance; the held-out **test set should not be repeatedly used to choose model settings**.
2. Selected classes are balanced, but the published shards are approximately 1:5 real:generated; report the artificial class balance.
3. Generated-image source labels and original image encoding may lead to shortcuts. Better source-matched controls and audits are needed.
4. JPEG quality factors do not correspond perfectly to a uniform compression strength across images, and differences can vary with image content.
5. DCTs are computed from decoded/resized pixels rather than extracting quantized coefficients from the JPEG file.
6. Confidence intervals and larger multi-shard evaluations are future work.
7. No learned CNN detector has yet been trained; that is an M2 task.
8. **No AI-edited-image experiment has yet been performed**; this pilot measures real versus fully AI-generated images.

## Current M1 evidence files (local only)

```text
results/defactify_pilot/
  experiment.json
  metrics.csv
  selected_manifest.csv
  accuracy_vs_qf.png
```

Copy an appropriately captioned plot into the M1 report/figures directory for submission. Do **not** fabricate missing results, generator-specific numbers or uncertainty intervals.
