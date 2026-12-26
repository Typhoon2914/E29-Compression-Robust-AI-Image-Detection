# E29 — Compression-Robust Detection of AI-Generated Images

**CSE 681 — Advanced Digital Image and Video Processing | Fall 2026**

A study of how JPEG recompression affects the ability to distinguish real photographs from AI-generated images. We compare classical discrete cosine transform (DCT) statistics with a fine-tuned DINOv2 vision transformer, using paired real and generated images from B-Free.

The M2 development experiments and M3 held-out evaluation are integrated into the `main` branch.

The Markdown files in `docs/` document historical development stages and should not be used as references for the current project status.

## Final results

Accuracy (%) on **400 held-out source pairs (800 images per condition)**. All detectors use the same test source IDs, JPEG conditions, and classification threshold of 0.5.

| Detector | Clean | JPEG 95 | JPEG 75 | JPEG 50 | JPEG 30 |
|---|---:|---:|---:|---:|---:|
| DCT 128 (baseline) | 58.8 | 56.0 | 51.9 | 50.1 | 50.0 |
| DCT 512 | 98.1 | 70.9 | 52.9 | 48.9 | 48.3 |
| DCT 512 + JPEG training | 97.1 | 90.9 | 82.5 | 72.5 | 65.3 |
| **DINOv2 504 FT8 + JPEG** | **98.3** | **98.0** | **95.0** | **91.6** | **88.9** |

![Held-out test accuracy across JPEG quality factors](results/model_comparison/accuracy_by_model.png)

At QF30, the selected detector achieves **23.6 percentage points** higher accuracy than the strongest compression-trained classical baseline (88.9% vs. 65.3%), with ROC-AUC of 0.970. On clean images, DINOv2 and clean-trained DCT 512 perform similarly. JPEG augmentation substantially improves robustness compared with clean-only fitting.

The primary comparison retains a common threshold of 0.5. A secondary validation-selected threshold of approximately 0.89 reduces mean false alarms from 10.5% to 3.4%, while increasing mean misses from 0.8% to 6.1% across the five test conditions.

Full measurements: [model comparison metrics](results/model_comparison/metrics.csv) · [DCT predictions](results/model_comparison/dct_predictions.csv) · [DINOv2 predictions](results/bfree_dinov2_504_ft8_jpeg/test_vs_validation/predictions.csv) · [threshold comparison](results/bfree_dinov2_504_ft8_jpeg/test_vs_validation/threshold_comparison.csv).

## Project milestones

| Milestone | Completed work |
|---|---|
| M1 — Proposal | Literature review, feasibility, dataset/provenance investigation, DCT pilot on Defactify and JPEG evaluation protocol. |
| M2 — Development | Matched B-Free partitions; train classical DCT, MobileNetV3-Small and DINOv2-Small configurations; investigate resolution, JPEG augmentation and fine-tuning depth on development-validation data. |
| M3 — Final evaluation | Carry the selected frozen DINOv2 checkpoint forward; compare against the three DCT baselines on held-out test pairs; analyze robustness, error types, ablations, threshold trade-offs and reproducibility. |

## Dataset and partitions

### Main benchmark: B-Free

[B-Free project and download page](https://grip-unina.github.io/B-Free/) · [Research paper](https://arxiv.org/abs/2412.17671)

- Real images originate from the MS-COCO 2017 training collection.
- Generated counterparts use Stable Diffusion 2.1 self-conditioning.
- The archives contain 51,517 matched source pairs: one photograph and one generated counterpart per source ID.
- COCO annotations use CC BY 4.0; original photographs retain their individual licenses. Respect the B-Free release terms and original image rights. The dataset archives and extracted evaluation images are not redistributed here.
- M1 used the [Defactify dataset](https://huggingface.co/datasets/Rajarshi-Roy-research/Defactify_Image_Dataset) for a pilot, not for the final comparison.

The 10,304 IDs in the published `valid_list.csv` also occur in `train_list.csv`. We reserve the entire published validation-ID pool before drawing development pairs from the remaining 41,213 IDs. Sampling uses **seed 681**.

| Partition | Source pairs | Images | Purpose |
|---|---:|---:|---|
| Neural fitting | 9,600 | 19,200 | Update weights |
| Epoch selection | 400 | 800 | Choose neural checkpoint within each run |
| Development validation | 400 | 800 | Compare configurations, ablations and select secondary threshold |
| Held-out test | 400 | 800 | Final evaluation only |
| **Total distinct IDs** | **10,800** | **21,600** | |

The classical DCT detectors fit on the combined 10,000-pair training pool. The neural detectors use 9,600 of these pairs for weight updates and the remaining 400 for epoch selection. The separate development-validation and test sets do not overlap with training or each other. Labels and all recompressed variants of a source stay together.

### Exact source IDs

Use the saved manifests rather than relying on the seed alone. Each row identifies the split, source ID, label (0 = real, 1 = generated) and original image path inside its ZIP archive. The DINOv2 manifest additionally records the role of each pair.

- [DCT 128 manifest](results/bfree_dct_10k/manifest.csv)
- [DCT 512 manifest](results/bfree_dct_10k_512/manifest.csv)
- [DCT 512 + JPEG manifest](results/bfree_dct_10k_512_jpeg_aug/manifest.csv)
- [Selected DINOv2 manifest](results/bfree_dinov2_504_ft8_jpeg/manifest.csv)

Preserve leading zeros in the 12-digit source IDs. Selecting by source ID rather than individual image ensures that both members remain in the same partition.

## Methods and experimental protocol

### Classical DCT detector

Convert the image to luminance, partition it into non-overlapping 8×8 blocks, apply a 2-D DCT and summarize the log-magnitude coefficients with their means and standard deviations at each frequency. Five luminance statistics produce a total of 133 features. A training-fitted scaler and L2-regularized logistic regression classify each image.

- **DCT 128:** resize to 128×128, clean training.
- **DCT 512:** preserve 512×512 input size, clean training.
- **DCT 512 + JPEG:** same resolution, train on clean and four independently recompressed views.

### Learned detector

The selected model is **DINOv2-Small (ViT-S/14), 504 FT8 + JPEG**. The pretrained self-supervised visual backbone is adapted to supervised binary classification using a two-output linear head.

| Setting | Configuration |
|---|---|
| Input | Native 504×504 crop (random in training; center in evaluation) |
| Fine-tuning | Last 8 transformer blocks + classification head and final normalization |
| Epochs | 8 |
| Microbatch / gradient accumulation | 1 / 4 |
| Optimizer | AdamW |
| Backbone / head learning rate | 2e-5 / 2e-4 |
| Weight decay | 0.01 |
| Loss | Two-class cross-entropy |
| JPEG augmentation | Uniform sampling from clean, QF95, QF75, QF50, QF30 |
| Seed | 681 |
| Epoch selection | Highest clean ROC-AUC on the 400 epoch-selection pairs |

The original run settings are saved in [experiment.json](results/bfree_dinov2_504_ft8_jpeg/experiment.json).

### Model selection (M2)

The learned configurations were compared on the same **400 development-validation pairs**. The 504-pixel FT8 JPEG-augmented DINOv2 achieved the highest observed accuracy among all learned configurations under all five evaluated conditions, so it was selected before the final held-out evaluation.

| Model | Clean | QF95 | QF75 | QF50 | QF30 |
|---|---:|---:|---:|---:|---:|
| DCT 128 | 58.50 | 57.13 | 52.50 | 50.00 | 50.00 |
| DCT 512 | 98.38 | 71.38 | 51.63 | 48.88 | 47.38 |
| DCT 512 + JPEG | 96.50 | 90.00 | 81.13 | 75.00 | 66.63 |
| MobileNetV3 224 | 76.00 | 74.25 | 67.63 | 62.38 | 57.75 |
| DINOv2 224 FT4 | 81.38 | 79.38 | 74.00 | 68.38 | 66.13 |
| DINOv2 504 FT4 | 95.13 | 93.88 | 90.00 | 85.25 | 76.50 |
| DINOv2 504 FT4 + JPEG | 94.00 | 93.50 | 93.13 | 91.38 | 87.63 |
| **DINOv2 504 FT8 + JPEG** | **98.50** | **98.25** | **95.00** | **93.13** | **88.63** |

These are the original M2 validation accuracies (%), not M3 test scores. The ablations compare the effect of DCT resolution, JPEG-aware training, the DINOv2 input pipeline and fine-tuning depth. The 224-to-504 contrast changes both resolution and crop/resize preprocessing, so it is not a pure resolution ablation.

### Final evaluation (M3)

 Compare the saved winning learned checkpoint with the three fixed DCT models on 400 previously reserved test pairs. Evaluate each independently on clean images (no additional JPEG encoding) and JPEG quality factors 95, 75, 50 and 30. Recompression is applied identically to both classes, after model-specific preprocessing, using Pillow with 4:4:4 chroma sampling.

The main metrics are accuracy, ROC-AUC, false positive rate (real classified as generated) and false negative rate (generated classified as real). Each metric uses the appropriate denominator of 800 images or 400 images per class.

## Getting started

Run commands from a local checkout of the repository root. A working Python 3 environment with PyTorch and the required scientific libraries is necessary. GPU acceleration is optional for evaluation and recommended for neural training.

```bash
git clone https://github.com/Typhoon2914/E29-Compression-Robust-AI-Image-Detection.git
cd E29-Compression-Robust-AI-Image-Detection
git checkout main
python -m venv .venv
```

Activate your environment:

- Windows PowerShell: `.\.venv\Scripts\Activate.ps1`
- Linux/macOS: `source .venv/bin/activate`

Install compatible dependencies:

```bash
python -m pip install -r requirements.txt
python -m pip install torch torchvision
```

For GPU training, install the appropriate CUDA-enabled PyTorch build for your hardware. DINOv2's architecture is loaded via PyTorch Hub, which may require internet access on first use.

### Recorded experimental environments

| Stage | Recorded machine/software |
|---|---|
| M2 training | Ryzen 5 7600; NVIDIA RTX 5060 Ti (16 GB VRAM); 16 GB DDR5-6000 RAM; PyTorch 2.11.0+cu128; CUDA 12.8; scikit-learn 1.9.1 |
| M3 evaluation | CPU, Linux; Python 3.12.16; PyTorch 2.15.0; Torchvision 0.29.2; scikit-learn 1.10.0 |

The full training environment was not locked. The M3 evaluation also recorded NumPy 2.5.5, SciPy 1.18.1, Pillow 13.0.0, Matplotlib 3.11.2, pandas 3.1.2, PyArrow 27.0.0 and joblib 1.6.0. These are recorded versions, not a claim that the root compatibility requirements constitute an exact lock. In particular, the recorded Pillow and pandas versions fall outside the current root requirements ranges; use a separate environment if recreating the reported evaluation environment. Minor hardware/software differences can change individual predictions.

### Prepare the data

Download the two image archives from B-Free into `DataSet/` without extracting them. They occupy approximately 44 GB combined. The original CSV ID lists are already stored in the repository.

```text
DataSet/
├── COCO_real_512.zip
├── SD2.1_selfconditioned.zip
├── train_list.csv
└── valid_list.csv
```

| File | Recorded MD5 |
|---|---|
| COCO_real_512.zip | `41741e8e81e61455d01455452fcf15ae` |
| SD2.1_selfconditioned.zip | `a96855ced782ce09b6139ba68af94dd0` |
| train_list.csv | `06581da53bf81741501396d71eb7ec5f` |
| valid_list.csv | `72e7b4be2d049029dbedca7e75af91b0` |

Do not commit local image archives, extracted images, caches, virtual environments or private data.

## Reproduce M3 without retraining

### 1. Check the saved checkpoints

| Detector | Checkpoint path |
|---|---|
| DCT 128 | [bfree_dct_logreg.joblib](results/bfree_dct_10k/bfree_dct_logreg.joblib) |
| DCT 512 | [bfree_dct_logreg.joblib](results/bfree_dct_10k_512/bfree_dct_logreg.joblib) |
| DCT 512 + JPEG | [bfree_dct_logreg.joblib](results/bfree_dct_10k_512_jpeg_aug/bfree_dct_logreg.joblib) |
| DINOv2 504 FT8 + JPEG | [dinov2_small_best.pt](results/bfree_dinov2_504_ft8_jpeg/dinov2_small_best.pt) |

Each run directory additionally contains its manifest and experiment configuration. Load checkpoints only from a trusted repository.

### 2. Build the fixed evaluation archives

```bash
python src/build_eval_pairs.py
```

This reads the saved DINOv2 manifest, checks for source-ID overlap and duplicate image contents across splits (using ZIP CRC32 and file size), and creates `DataSet/validation_400_pairs.zip` and `DataSet/test_400_pairs.zip`. It does **not** resample the IDs.

### 3. Evaluate the selected model and classical references

```bash
python src/compare_test_vs_validation.py --device cpu
python src/compare_models.py
python src/tune_threshold.py
```

The first command loads the trained DINOv2 checkpoint and scores both partitions. The second loads the three DCT classifiers and compares them with the saved DINOv2 scores. The third selects the secondary threshold using development-validation scores and reports its held-out performance.

**Note:** These commands regenerate files in the existing results directories. Run in a separate local checkout or back up the original result records before rerunning. Avoid using the test results to change the chosen model or its threshold.

### 4. Locate the outputs

| File | Contents |
|---|---|
| [metrics.csv](results/model_comparison/metrics.csv) | Four-detector validation/test metrics across all QFs |
| [dct_predictions.csv](results/model_comparison/dct_predictions.csv) | Per-image DCT scores and predicted labels |
| [accuracy_by_model.png](results/model_comparison/accuracy_by_model.png) | Held-out accuracy curves |
| [predictions.csv](results/bfree_dinov2_504_ft8_jpeg/test_vs_validation/predictions.csv) | Per-image DINOv2 scores and predicted labels |
| [threshold_comparison.csv](results/bfree_dinov2_504_ft8_jpeg/test_vs_validation/threshold_comparison.csv) | Threshold and error-rate comparisons |

The M2 run-level metrics and histories remain separate from M3 outputs.

## Optional: retrain the M2 configurations

Retraining is **not necessary** for reproducing the M3 comparison. Use new output directories to avoid overwriting the recorded checkpoints and predictions.

```bash
python src/run_bfree_dct_zip.py --n-train 10000 --n-val 400 --n-test 400 --image-size 128 --seed 681 --out-dir results/retrain_dct_128
python src/run_bfree_dct_zip.py --n-train 10000 --n-val 400 --n-test 400 --image-size 512 --seed 681 --out-dir results/retrain_dct_512
python src/run_bfree_dct_jpeg_aug_zip.py --n-train 10000 --n-val 400 --n-test 400 --image-size 512 --seed 681 --out-dir results/retrain_dct_512_jpeg
python src/train_bfree_dinov2_zip.py --n-train 10000 --n-val 400 --n-test 400 --selection-pairs 400 --preprocess crop --image-size 504 --batch-size 1 --grad-accum-steps 4 --epochs 8 --unfreeze-last 8 --head linear --lr 0.00002 --head-lr 0.0002 --weight-decay 0.01 --jpeg-augmentation --seed 681 --out-dir results/retrain_dinov2_504_ft8_jpeg
```

Compare regenerated manifests to the stored manifests before interpreting new measurements. The standard training runs reserve the test partition without evaluating it. The M3 scripts above target the original saved runs by default, not these new output folders.

## Limitations

- The benchmark uses one generator (Stable Diffusion 2.1) and one source of real photographs (COCO). Results do not establish cross-generator generalization or local-edit detection.
- A single training seed and the fixed test subset do not measure variation across repeated training runs or independent datasets.
- The pipelines differ in input preprocessing and augmentation exposure. Comparisons characterize the complete detector pipelines.
- JPEG-aware training improves robustness in the evaluated conditions, but real-image false alarms remain substantial under severe compression.
- The work compares against the project's specified classical DCT baseline; it does not claim to outperform published state-of-the-art detectors on unmatched benchmarks.

## References

- Guillaro et al., [A Bias-Free Training Paradigm for More General AI-Generated Image Detection (B-Free)](https://arxiv.org/abs/2412.17671), CVPR 2025.
- Oquab et al., [DINOv2: Learning Robust Visual Features without Supervision](https://arxiv.org/abs/2304.07193), TMLR 2024.
- Pontorno, Guarnera and Battiato, [On the Exploitation of DCT-Traces in the Generative-AI Domain](https://doi.org/10.1109/ICIP51287.2024.10648013), ICIP 2024.
- Wang et al., [CNN-generated images are surprisingly easy to spot... for now](https://arxiv.org/abs/1912.11035), CVPR 2020.

The final report provides the full bibliography, methodology and detailed analysis. Milestone reports belong under `reports/`, with the final report and LaTeX source under `reports/M3/`.

