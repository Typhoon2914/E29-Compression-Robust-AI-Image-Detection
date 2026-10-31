# Defactify DCT pilot for M1

## Current source data

Use one downloaded Parquet shard per dataset-defined split, placed in:

```text
DataSet/Defactify/
  train-00000-of-00007.parquet
  validation-00000-of-00002.parquet
  test-00000-of-00008.parquet
```

Local inspection on 2026-10-31:
- Train: 1,000 real + 5,000 generated
- Validation: 734 real + 3,766 generated
- Test: 937 real + 4,688 generated
- Exact-caption overlaps across split files were observed (4 train/validation, 6 train/test, 8 validation/test).

These numbers describe the **three downloaded shards**, not the entire published dataset.

## Run on Windows with Mamba

In repository root:

```powershell
mamba activate e29
python -m pip install -r requirements.txt
python src/run_defactify_dct_pilot.py --data-dir DataSet/Defactify
```

By default it selects 200 real + 200 generated training images, 100 + 100 validation images, and 100 + 100 test images. Within the generated class it samples roughly evenly from five generators. The script removes exact cross-split normalized-caption matches and checks normalized-pixel SHA-256 duplication among selected images.

The classifier uses 8×8 luminance DCT-II summary statistics with a StandardScaler and logistic regression, trained on clean normalized 128×128 images. Validation and test use the same fixed classifier for clean and JPEG QF 95/75/50/30.

Output is ignored by Git:

```text
results/defactify_pilot/
  metrics.csv
  selected_manifest.csv
  experiment.json
  accuracy_vs_qf.png
```

For a particularly small smoke run, use:

```powershell
python src/run_defactify_dct_pilot.py --n-train 30 --n-validation 20 --n-test 20
```

Do **not** report smoke results or image metrics as final research conclusions. Use the default or larger pilot for M1 and record exact sample sizes.

## Research integrity checks

- Original dataset fractions are approximately 1 real : 5 generated. Our pilot balances binary classes, so its accuracy does **not** represent performance on the dataset's natural prevalence.
- Only **one shard** per provided split is used; cannot claim whole-dataset performance.
- Source IDs are not provided in these Parquet columns. Exact caption matching is only a partial proxy for near-duplicate control; look for repeated/near-identical images later.
- The generated images have model labels in `Label_B`, but caption-matched samples are not necessarily pixel-aligned images.
- DCT is calculated from decoded normalized pixels, **not** read directly from quantized JPEG bitstream coefficients.
- Standardization is applied identically to both classes before JPEG tests. Original file processing may still be a confounder.
- Test should be treated as held out; do not optimize feature design or hyperparameters based on repeated test runs.
- Results must not be invented. State measured values from `metrics.csv` and the exact method from `experiment.json`.
- Check the dataset authors' usage/licensing terms before redistributing samples or including large image galleries.

## M1 report evidence

Summarize dataset counts, sampling procedure, JPEG settings and baseline classifier; insert a table of actual validation/test metrics by QF and the accuracy curve. Explain limitations and identify the learned CNN detector as work for M2.
