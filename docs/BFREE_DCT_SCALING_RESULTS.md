# B-Free DCT scaling — locally measured validation results

**Provenance:** Results copied from terminal output supplied by the project team on 2026-11-01. The assistant did not run the 40 GB dataset locally; the underlying ZIP archives and checkpoints are kept on the user's machine.

## Experiment

Scripts: `src/run_bfree_dct_zip.py`

Dataset: B-Free real COCO 512 / SD2.1 selfconditioned image pairs. All 51,517 COCO IDs had a corresponding real and generated image in the user's ZIP index. Official `valid_list.csv` has 10,304 IDs, all of them also in the 51,517-row `train_list.csv`; the script removes these from fitting and internal validation, reserving them for sealed testing.

Both runs use seed 681, 400 validation source IDs (800 images), a clean-trained 133-feature DCT/logistic-regression classifier, and fixed JPEG QFs 95, 75, 50, 30. The same validation IDs are selected for each n-train value.

## Measured results

| Training pairs | Validation QF | Accuracy | ROC-AUC |
| ---: | --- | ---: | ---: |
| 1,000 | clean | 0.581 | 0.594 |
| 1,000 | 95 | 0.555 | 0.593 |
| 1,000 | 75 | 0.520 | 0.571 |
| 1,000 | 50 | 0.500 | 0.488 |
| 1,000 | 30 | 0.500 | 0.472 |
| 5,000 | clean | 0.590 | 0.602 |
| 5,000 | 95 | 0.570 | 0.599 |
| 5,000 | 75 | 0.517 | 0.566 |
| 5,000 | 50 | 0.501 | 0.478 |
| 5,000 | 30 | 0.500 | 0.469 |

Wall-clock times supplied by the same local run: 93.79 s (1k pairs) and 264.66 s (5k pairs). These timing figures depend on the machine, I/O, cache and workload.

### Interpretation and limitations

- Clean validation accuracy increases from 58.1% to 59.0% (+0.9 percentage points). Clean ROC-AUC rises from 0.594 to 0.602.
- JPEG QF 95 accuracy rises by 1.5 percentage points. At QF 50/30, accuracy remains near the 50% chance level for this balanced dataset.
- QF 30 ROC-AUC is below 0.5 for both experiments, indicating ranking is reversed or indistinguishable; inspect confusion matrices and scores to distinguish collapse from systematic inversion.
- The same small fixed validation pool was evaluated on both runs; findings are not reliable proof that increasing data always improves performance.
- Results on B-Free and previous Defactify results are from different source distributions and must not be compared as model improvements.
- No held-out test results are reported here. Keep the reserved B-Free test pool untouched during method selection.
- The DCT feature extractor is a simple frequency-statistics baseline, not a reproduction of the full B-Free paper.

## Recommended next step

Train a pretrained MobileNetV3-Small on B-Free with `src/train_bfree_cnn_zip.py`, first head-only, then controlled fine-tuning and JPEG augmentation using the **same validation source IDs and JPEG conditions**. Keep all runs in separate result directories, and report measured output rather than assuming CNN accuracy will improve.
