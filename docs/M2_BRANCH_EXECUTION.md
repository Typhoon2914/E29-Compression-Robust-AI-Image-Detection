# E29 M2 experiment branch

**Branch:** \`research/m2-experiments\` (branched from existing \`main\`). All new implementation commits belong to this branch. **Do not merge into main until reviewed.**

**Scientific status:** The scripts have synthetic ZIP CI tests; no real B-Free E0–E4 results are claimed. The original M1 baseline outputs and datasets remain local and unchanged.

## Quick local setup (Windows PowerShell)

From existing clone \`F:\Masters\2nd\Image Processing\Repo\E29_Diff_Images\`:

\`\`\`powershell
git status --short
git fetch origin
git switch --track origin/research/m2-experiments
mamba activate e29
python -m pip install -r requirements.txt
\`\`\`

If \`git status --short\` shows changes, commit or stash them before switching branches. GitHub Desktop alternative: Fetch origin, then Current Branch → \`research/m2-experiments\`. Switching branches **does not remove Git-ignored \`DataSet/\` and \`results/\` files**, which must remain local.

### B-Free source files (no extraction required)

\`\`\`text
DataSet/COCO_real_512.zip
DataSet/SD2.1_selfconditioned.zip
DataSet/train_list.csv
DataSet/valid_list.csv
\`\`\`

The observed ZIP index contains 51,517 matched image pairs. The 10,304 published \`valid_list.csv\` source IDs are **reserved as sealed test pool**; neither the E0–E3 trainer nor its cache reads test images. Its 5k/400 paired source-ID partition uses the same selection function and seed 681 as the previous B-Free experiments.

## Run E0 → E3 sequentially (E4 afterward)

All commands from repository root. Data stays in ZIPs; feature arrays, models, manifests and prediction CSVs are under git-ignored \`results/\`. **Do not add \`--evaluate-test\`**.

### E0 — diagnose historical 5k DCT model, no retraining

\`\`\`powershell
python src/m2_classical_experiments.py e0 --data-dir DataSet --out-dir results/m2_e0
\`\`\`

Requires your existing \`results/bfree_dct_5k/bfree_dct_logreg.joblib\` and \`results/bfree_dct_5k/manifest.csv\`. Saved outputs: \`metrics.csv\`, \`predictions.csv\`, \`score_distributions.png\`, \`auc_by_qf.png\`, \`split_registry.json\`, \`experiment.json\`. Measures clean train-vs-validation gap; inspect QF30 real/fake score histograms and confusion counts. Do not infer overfitting without a measurable train-val gap.

### E1 — grouped CV classifier sweep

\`\`\`powershell
python src/m2_classical_experiments.py e1 --data-dir DataSet --n-train 5000 --n-val 400 --cv-pairs 1000 --out-dir results/m2_e1
\`\`\`

Searches L2 logistic \`C=[.001,.01,.1,1,10,100]\`, LinearSVC \`C=[.1,1,10,100]\`, RBF SVC \`C=[.1,1,10,100]\` and \`gamma=['scale',.001,.01,.1]\`. All use standardized original F0 features, three \`GroupKFold\` splits by source ID, **same 1k randomly selected source pairs for every CV candidate**, and fixed 5k source-pair refitting for selected winner in each family. Per-family winner is selected by clean grouped-CV ROC-AUC. JPEG curves are validation diagnostics, not additional free hyperparameter search.

Output: \`cv_search.csv\`, \`selected_hyperparameters.json\`, \`metrics.csv\`, per-image validation \`predictions.csv\`, each family checkpoint and plots. RBF grid is quadratic and may be slow; avoid increasing \`--cv-pairs\` blindly.

### E2 — feature ablations F0/F1/F2

Read E1 selected parameters and choose one explicit classifier/config. For example, **only if that selection is the correct E1 result**:

\`\`\`powershell
python src/m2_classical_experiments.py e2 --data-dir DataSet --family logistic --c 0.1 --out-dir results/m2_e2
\`\`\`

Compare:
- **F0 (133):** M1 unchanged DCT feature vector.
- **F1 (144):** F0 + 11 AC frequency-band energy and magnitude descriptors.
- **F2 (184):** F1 + selected 8 AC coefficient positions × (4 quantiles + near-zero fraction).

Keep model family/C fixed across the feature ablation, rather than optimizing separately on validation for each feature set. Export per-image predictions and JPEG robustness curves.

### E3 — equal-source-volume JPEG augmentation

Use the E1/E2 model and feature choice, e.g.:

\`\`\`powershell
python src/m2_classical_experiments.py e3 --data-dir DataSet --family logistic --c 0.1 --features f1 --out-dir results/m2_e3
\`\`\`

Compares clean-only and **one seeded QF assignment per source ID** from clean/QF95/QF75/QF50/QF30. Applies the same QF to both real/fake members of a source pair. This holds the number of training images fixed and prevents augmentation from silently increasing the effective sample count. It is *not* the full 5x augmentation ablation; that is an optional later experiment. Evaluate each at the fixed clean/95/75/50/30 validation conditions.

### E4 — learned CNN (optional CUDA check first)

\`\`\`powershell
python -c "import torch, torchvision; print(torch.__version__,torchvision.__version__,torch.cuda.is_available())"
python src/train_bfree_cnn_zip.py --data-dir DataSet --n-train 2000 --n-val 400 --selection-pairs 200 --epochs 4 --batch-size 16 --out-dir results/m2_e4_cnn_head
\`\`\`

Expected: pretrained MobileNetV3-Small; 1,800 source pairs for head training, 200 *training-derived* pairs for checkpoint selection, 400 fixed external development-validation pairs only for selected-checkpoint comparison. Frozen BatchNorm stays in eval mode; only requested final trainable blocks update. Exports model checkpoint, \`training_history.csv\`, \`metrics.csv\`, and per-image \`predictions.csv\`. The first run may download ImageNet pretrained weights.

**Not yet GPU-tested on actual B-Free images.** The CNN may not outperform DCT; no result should be claimed in advance. For a *strictly paired head-to-head*, align the source-ID training/fitting sizes and add a common-resolution DCT experiment after the initial feasibility run.

## Feature-cache integrity

- \`results/m2_feature_cache/<hash>/\` stores cached F2 feature arrays and group IDs, **not raw images**.
- Hash includes the ZIP paths' file name/size/mtime, exact train/validation source-ID hashes, image size, and fixed feature schema. Changing any of these causes a fresh cache.
- E0/E1/E2/E3 with same settings reuse original decoded clean and per-QF validation features; each training mode is independently cached.
- If the code or feature definition changes, bump \`FEATURE_SCHEMA\` in \`src/m2_features.py\` to prevent stale cache use.

## Cautions and next science steps

1. Don't use the reserved B-Free published validation IDs for tuning—they are reserved as **test**.
2. Report all JPEG QFs and ROC-AUC alongside 0.5-threshold accuracy/balanced accuracy. AUC below 0.5 can indicate score reversal rather than complete absence of information.
3. Training scores and held-out validation scores must be compared before diagnosing overfitting.
4. Do not treat multiple JPEG variants of one source image as independent validation/test samples.
5. F0/F1/F2 and DCT/CNN should be compared on identical validation source IDs and disclosed preprocessing. The CNN is initially 224px and DCT 128px, so a matched-input-resolution comparison is a later controlled ablation.
6. Repeated seeds and source-group bootstrap confidence intervals require additional implementation before final M3 reporting.
7. LightGBM, alternative CNN architectures, localized edit detection and the full 51,517-pair learning curve are subsequent tasks, not attempted in this branch's first research pass.
8. The scientific experiment scripts are not automatic CI on the full 40GB dataset; GitHub synthetic test images do not provide meaningful detection scores.

## Next expected evidence

From the first real run, copy the printed E0 confusion counts (\`tn, fp, fn, tp\`), train-vs-val clean ROC-AUC, and plot interpretation. Then run the frozen E1 sweep. Do not modify the previous \`results/bfree_dct_5k\` outputs.

### Notes for reviewers

This implementation is a research **development branch**. No claim of improved model accuracy is made by the code changes. Only measured real-data experiments with archived source-ID manifests and reproducible metrics may support performance claims.
