# E29 — Controlled experiment action plan

Status: **planned**, not executed. Prepared 2026-11-02 from measured B-Free/Defactify M1 pilot results and review of the current E29 scripts. This is the source-of-truth roadmap, not a report of new results.

## Research objective

Determine whether (a) more informative DCT features, (b) nonlinear classifiers, (c) JPEG-aware training or (d) pretrained CNN representations improve discrimination of COCO real vs SD2.1 self-conditioned generated images **under JPEG recompression**. AI-edited images are outside the currently measured binary task; a separate editing experiment will be needed.

## Baseline evidence to preserve (do not overwrite)

- Defactify M1 test: clean accuracy 0.660, AUC 0.760; QF30 accuracy 0.605, AUC 0.644. 400 train, 200 validation and 200 test images. Different domain from B-Free; don't make cross-dataset improvement claims.
- B-Free, 1,000 train pairs, 400 validation pairs: clean acc 0.581, AUC 0.594; QF30 acc 0.500, AUC 0.472.
- B-Free, 5,000 train pairs, same 400 validation pairs: clean acc 0.590, AUC 0.602; QF30 acc 0.500, AUC 0.469.
- No B-Free reserved-test results yet, and no measured CNN results. Do not claim either.

## Fixed experimental protocol (freeze before comparisons)

1. Source: `DataSet/COCO_real_512.zip`, `SD2.1_selfconditioned.zip`, `train_list.csv`, `valid_list.csv`; archives stay local, no extraction necessary.
2. B-Free's 10,304 valid-list IDs also occur in the original train-list. **Reserve all those IDs as sealed test pool and remove from development**; use the remaining 41,213 IDs for training/CV and independent model-comparison validation. Every COCO source ID contributes a real and generated image to the **same** partition.
3. Freeze internal validation identities: seed=681 and `n-val=400` matching current `choose_splits`. Freeze primary training pool (5,000 paired IDs) for classifier/feature comparisons. Keep a copy of the IDs and SHA-256 of source manifests in a `split_registry.json`; note that implementing this registry is pending.
4. **Never tune on held-out B-Free test**. For hyperparameter search, use 3-fold `StratifiedGroupKFold` or group-aware CV on training IDs, keeping real/generated images together. Any scaler, histogram bin fit, or other learned preprocessing belongs inside the CV Pipeline. Keep 400-pair internal validation for confirming a short-list of CV-selected methods; don't run unlimited selection rounds against it.
5. Primary criterion for robustness selection: mean internal-validation ROC-AUC across QF 95,75,50,30. Always report clean AUC and worst-QF AUC separately, plus balanced accuracy, TPR/FPR, confusion matrices and runtime. Do not select a model based on its test performance. If a clean-only benchmark is the declared goal, use clean CV ROC-AUC for that specific selection and state it in advance.
6. Baseline classical comparison: resize RGB to 128x128 bicubic, extract DCT from luminance, same 133 features, identical images, JPEG recompression applied independently to the same preprocessed source at QF 95/75/50/30 with Pillow and 4:4:4. 128 vs 224/256/512 is a **separate preprocessing ablation**; final DCT/CNN head-to-head should also report a common-resolution condition.
7. Every run gets a separate `results/<experiment_id>/` folder with configuration, source ID manifest, code commit SHA, environment/library versions, metrics CSV, per-sample validation predictions, and saved model/checkpoint. These outputs stay local and Git-ignored. Commit lightweight summary tables/plots under a dedicated `reports/M2/evidence/` folder after validation.
8. For repeated seeds, either fix validation IDs while changing the training subsample/initialization, or document entirely separate development folds. Do not silently mix both. Use 681–685 for 3–5 repetitions once the method is shortlisted.
9. Bootstrap 95% CIs by resampling paired **source IDs**, not individual real/fake images. For detector differences, use paired resampling with the same sampled IDs. Pre-register final chosen models and source IDs before touching the reserved test.
10. The final test should be run once for frozen candidates (for example 2,000 reserved source pairs, fixed before evaluation) after all selections and CI code are ready.

## Exact first five experiments

| Order | ID | Priority | Hypothesis / independent variable | Controlled variables | Metric / decision evidence | Output |
|---|---|---|---|---|---|---|
| 1 | E0_DIAG | High | Failure under strong JPEG is due to threshold collapse, altered score ranking or both; vary **JPEG QF** only. | Existing saved 5k DCT model, source IDs, feature extraction, threshold. | Confusion matrices, predicted-positive fraction, score distributions for both classes, ROC-AUC, train-vs-val clean gap. | `diagnostics.csv`, per-image probabilities and plots. |
| 2 | E1_CLASS | High | Linear-vs-nonlinear decision surface and L2 strength affect discrimination; vary **classifier, C, gamma**. | Same 5k training pairs, same 133 features, grouped CV, validation pairs, QF conditions. | Grouped-CV AUC, validation clean and mean/worst-QF AUC, fitting time. | Classifier comparison with selected configs and CV details. |
| 3 | E2_FEATURE | High | Frequency-band and selected coefficient distributions contain signal lost by mean/std; vary **feature groups F0,F1,F2**. | Fixed best baseline classifier selection protocol, source IDs, size and JPEG operations. | Validation AUC changes by QF, feature dimension and runtime; separate additive ablations. | Feature ablation table and annotated extractors. |
| 4 | E3_JPEG | High | Training on mixed QFs improves robustness; vary **clean-only vs balanced mixed-QF training**. | Same training source IDs, selected features, model family, validation pairs. | Clean, mean-QF and worst-QF AUC; paired confidence intervals when shortlisted. | Controlled robust-vs-clean curve and tradeoff table. |
| 5 | E4_CNN | High (M2) | Learned representations can improve performance; vary **head-only / last-block fine-tuning / optional JPEG augmentation**. | Same source-ID splits, QFs, evaluation protocol and declared comparable resolution. | Validation AUC and balanced accuracy by QF; training time, memory and loss curves. | Best checkpoint and classical-vs-CNN comparison. |

### E0 detailed acceptance checklist

- [ ] Read existing `results/bfree_dct_5k/metrics.csv` confusion counts for all QFs (already available, no training necessary).
- [ ] Implement a **read-only inference/diagnostics** script that loads the trusted saved `bfree_dct_logreg.joblib`, the selected validation source IDs from `manifest.csv`, and the local ZIPs; exports each source ID, true class, QF, score and prediction. No retraining necessary.
- [ ] Plot real/fake score histograms at clean/QF95/QF75/QF50/QF30 and inspect whether 50% accuracy arises from predicting only one class.
- [ ] Compute clean training metrics to quantify the train-validation gap. Do not call this overfitting without such evidence.
- [ ] Keep test sealed. Do not change the baseline weights as part of diagnosis.

First existing command (works now, repository root, PowerShell):
```powershell
Import-Csv .\results\bfree_dct_5k\metrics.csv |
  Format-Table split,qf,tn,fp,fn,tp,accuracy,roc_auc -AutoSize
```

### E1 detailed search

- Default logistic regression L2/C=1 remains the baseline. Explicitly tune L2 C in `[0.001,0.01,0.1,1,10,100]`; smaller C = stronger regularization. L1 and Elastic Net (`saga`) are second-pass, not required for initial E1.
- Linear SVM: `LinearSVC(C in [0.1,1,10,100])`.
- RBF SVM: `SVC(kernel='rbf', C in [0.1,1,10,100], gamma in ['scale',0.001,0.01,0.1])` using decision scores for ROC-AUC. Do not set `probability=True` during the search; calibrate later on training-derived data if probabilities are needed.
- Ensure grouped CV by source ID and scaling *inside each CV fold*. RBF can become costly at 10k examples; screen configurations on a smaller fixed subset (e.g. 1k pairs) and validate a shortlist on 5k pairs.
- Select using CV results, compare selected methods on the same fixed 400-pair validation IDs. Record train/CV/val gaps and execution time.
- **Implementation pending:** the current `run_bfree_dct_zip.py` only supports logistic regression, without these grids or a shared cached feature matrix.

### E2 feature groups

- F0: existing 133D features, including five luminance intensity summaries.
- F1: append ~12–20 predetermined low/mid/high AC energy and ratio features; define band memberships once (e.g., by u+v), exclude DC from total AC energy denominators and include numerical epsilon.
- F2: append a limited set of median/75th/90th percentile or near-zero occupancy statistics for ~8–12 preselected AC locations. Fix bins using training data only if histograms are fitted.
- Optional F3: selective Cb/Cr band features, not a blind 3x replication; test codec/subsampling bias before claiming improvements.
- Fit scalers and classifiers inside grouped CV. Prefer a clear ablation to blindly adding hundreds of features.
- **Implementation pending:** feature-v2 extractor, explicit feature schema/version and cache.

### E3 clean vs JPEG-aware training

- Maintain the same training source identities and balanced classes. For an initial *equal-data-volume* comparison, assign one training QF per pair using a seeded balanced schedule (clean,95,75,50,30), applying the same QF to real and generated members. Compare against clean-only training of the same 5k pairs.
- For a second ablation, include all QF versions of each source pair; normalize weights per source so 5 variants do not count as five independent source images. **Avoid scaling RBF SVM blindly to >50k correlated rows**.
- JPEG processing must be independent from the original preprocessed image, never sequential QF95→75→50→30. Hold out evaluation source IDs completely.
- Select based on internal validation mean-QF ROC-AUC with clean AUC as an explicit tradeoff; report all curves.
- **Implementation pending:** JPEG-aware classical training and sample/weight controls.

### E4 CNN (pretrained MobileNetV3-Small)

- Stage 1: frozen ImageNet pretrained feature extractor; train binary head; 224px, batch 16 (lower to 8 for OOM), 2k training pairs and 400-pair validation for initial feasibility.
- Stage 2: freeze most feature blocks, unfreeze last 1–2 with lower LR, compare using **same source IDs**; ensure frozen BatchNorm blocks stay in eval mode rather than updating statistics silently.
- Stage 3: repeat selected CNN config with mixed JPEG augmentation vs clean-only. Store validation predictions and select checkpoints using **training-derived early-stopping data**; reserve fixed 400-pair development validation for final shortlist comparison.
- Check that matching CUDA-enabled torch+torchvision are installed. The current `train_bfree_cnn_zip.py` exists but **has not yet been verified end-to-end on the user's real dataset/GPU**. Do not assume it improves on classical results.
- For the main architecture comparison, report DCT and CNN on identical test source IDs/QFs and at least one **common input resolution** (e.g., 224x224). 128px classical historical baseline remains separately documented.

## Subsequent experiments, not part of the immediate five

| ID | Priority | Hypothesis / independent variable | Controlled variables | Metrics / insight |
|---|---|---|---|---|
| E5_SIZE | Medium | 128/224(or256)/512 resolution and resize vs crop affect forensic evidence. | Same IDs/model/JPEG; change only spatial preprocessing. | Clean/JPEG AUC, runtime; whether bicubic resize erases traces. |
| E6_LEARNING | Medium | Increasing training source IDs helps after representation fixes. | Fixed method, seed and validation; vary n-train (250,500,1k,2.5k,5k). | Train-vs-val curves; identify data vs representation limits. |
| E7_GENERAL | High for final scope | Generator/domain change exposes shortcuts and distribution shift. | Frozen selected model, held-out source/generator sets. | Domain-specific AUC, balanced accuracy; do not tune on external test. |
| E8_EDIT | Future scope | Local image editing is harder/different than fully generated image detection. | Dedicated labeled edited-image dataset and specified task. | Edit-vs-real and/or three-class evaluation; no current experimental claim. |

## What the current scripts support today

- `src/run_bfree_dct_zip.py`: 133D features, clean-only logistic regression, ZIP streaming, grouped source split, fixed QF evaluation, saved model, validation-only default.
- `src/train_bfree_cnn_zip.py`: MobileNetV3-Small head/final-block training, optional JPEG augmentation and checkpoints; real CUDA training still unverified.
- `src/verify_m1_pilot.py`: integrity checks for the **Defactify** pilot outputs only.
- Proposed E0 score exports, grouped classifier grids, feature-v2, JPEG-aware classical trainer, uncertainty estimates and source-ID split registry are **not implemented yet**.

## Milestone gates

1. **E0 gate:** classification failures explained with per-class validation scores and confusion counts; report no overfitting claim without training metrics.
2. **Classical-method gate:** E1–E3 comparison completed on fixed validation IDs; pick a maximum of two shortlisted classical methods based on predeclared selection metrics and an explicit robustness/clean tradeoff.
3. **M2 gate:** CNN trained and validated on the same B-Free source IDs, with no reserved test evaluations or made-up CNN results; produce comparative graphs and configs.
4. **M3 gate:** freeze training recipe and checkpoint selection, run 3–5 seeds, conduct paired bootstrap CIs by source ID, and only then open an explicitly recorded sealed test subset. Include limitations, AI-edits scope disclaimer and experimental provenance.

## Workstreams for three students (proposal; confirm actual contribution)

- **Data / experiment integrity:** split registry, provenance, cached feature manifests, leakage/near-duplicate checks and CI.
- **Classical modelling:** diagnostics, grouped-CV classifier grid, frequency feature ablations and JPEG-aware training.
- **Learned modelling / evaluation:** MobileNetV3 experiments, per-QF plots, confidence intervals and report integration.

Integration contract: common `source_id`, `label`, `split`, `qf`, `model_id`, `seed`, `score`, `prediction` CSV schema so plots and model comparisons can be generated identically by one evaluation module.
