# Scaling the E29 image detector after M1

## What the verified pilot showed
The pilot produced identical `metrics.csv` after an independent local rerun, and the consistency validator passed. This verifies deterministic output under the same inputs and environment, **not** generalization to all image sources.

Classical test performance: clean accuracy 66.0%, ROC-AUC 0.760; QF 30 accuracy 60.5%, ROC-AUC 0.644. The JPEG trend is not monotonic.

## Preserve and save the baseline model
After pulling the latest code, rerun:

```powershell
mamba activate e29
python src/run_defactify_dct_pilot.py --data-dir DataSet/Defactify
```

The script now saves:
- `results/defactify_pilot/dct_logreg.joblib` — fitted StandardScaler + LogisticRegression
- `results/defactify_pilot/model_metadata.json` — image size, DCT feature protocol, dataset reference, seed

The `results/` folder and `*.joblib` are ignored by Git. Never load models from untrusted sources: joblib deserialization can execute arbitrary code.

Verify saved model on one authorized image:

```powershell
python src/predict_saved_dct.py --image "F:/path/to/a/test_image.jpg"
```

## Simple larger-data experiment without waiting for new datasets
Your first Defactify training shard has 1,000 real and 5,000 generated images. Run a validation-only fixed-method scaling experiment using more of that data:

```powershell
python src/run_defactify_dct_pilot.py --data-dir DataSet/Defactify --n-train 800 --n-validation 500 --validation-only --out-dir results/defactify_large_val
```

This uses 1,600 training images and 1,000 validation images, with no held-out test predictions computed. Compare **validation** metrics against the M1 pilot. Do not optimize on test scores.

## Larger matched-content experiment using 40 GB B-Free archives
B-Free includes real COCO photographs and source-conditioned SD 2.1-generated images. Its original `train_list.csv` and `valid_list.csv` are **not** disjoint; all validation IDs occur in the training list. Use `src/build_bfree_splits.py` to reserve validation IDs for testing and remove them from training before any learned fitting.

First inspect ZIP member filenames without extracting:

```powershell
python src/inspect_bfree_archives.py --data-dir DataSet
```

We need the observed filename conventions and available image pairs before writing a ZIP-based loader. Do not assume the ZIP member layout or dump 40 GB into Git.

After verifying pair matching, train a separate DCT baseline on a larger B-Free training subset and evaluate on the held-out B-Free subset. B-Free vs Defactify tests may measure source-domain generalization. They are **not directly comparable** without matched preprocessing and evaluation protocols.

## Research constraints
More data may improve generalization and reduce estimate variance, but it may also reveal source bias and reduce the reported accuracy. Do not repeatedly tune features based on the same held-out test examples. Report image IDs, splits, preprocessing, JPEG settings, class balance, model checkpoints, sample sizes, and limitations. Expand the CNN detector in M2, not as a prerequisite for M1 submission.
