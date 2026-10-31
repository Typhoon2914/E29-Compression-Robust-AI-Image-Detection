# E29 — Milestone 1 submission status (31 October 2026)

## Deliverables already prepared
- Project title, motivation and scope: **real vs fully AI-generated images** under JPEG recompression.
- Literature review: six references discussed, at least two from 2023–2026.
- Datasets: Defactify; one shard each from official train/validation/test, original labels inspected.
- Initial baseline: 8×8 luminance DCT statistics (133 total features) + scaled logistic regression.
- Real measured pilot: 200 real + 200 generated train; 100+100 validation; 100+100 test. Reproducible seed 681.
- JPEG test protocol: fixed clean-trained baseline, test both classes at QF 95, 75, 50, 30.
- Reported held-out test results: clean accuracy 0.660, QF30 accuracy 0.605; clean AUC 0.760, QF30 AUC 0.644. **Not monotonic across QFs.**
- Proposal covers feasible M2 learned model, MVP, optional JPEG augmentation, five risks/mitigations, equipment, and proposed three-person division.
- LaTeX and BibTeX **source only** in `reports/M1/tex/`. No PDF uploaded there.

## Before submission — action required
- [x] The report now has self-contained TikZ/PGFPlots figures; no external PNG dependencies.
- [ ] Cross-check text and numerical table against local `results/defactify_pilot/metrics.csv` and `experiment.json`.
- [ ] Confirm proposed role assignments and avoid attributing work not actually done by a member.
- [ ] Check the professor's submission instructions and what access the private GitHub repository requires.
- [ ] Verify paper references/bibliography and document source dataset usage rights (Defactify's card directs users to contact the authors).
- [x] Revised source compiled in a local check (7 pages, no missing graphics or unresolved citations). **The team must still compile and visually review on its own Windows machine**, then submit via the required LMS or instructor channel.
- [ ] Optionally commit **small** processed evidence only under `reports/M1/evidence/` (the raw Parquet datasets remain excluded).

## Reproducibility update (team-provided evidence)
- [x] Internal consistency verification passed, including split manifests, balanced counts, sample-image hashes and confusion-matrix arithmetic.
- [x] Independent rerun produced identical metrics.csv lines (no Compare-Object differences).
- [ ] The latest code can now save a trusted local model checkpoint after training; re-run to produce this artifact. Model checkpoints remain Git-ignored.

## Not expected to be complete at M1
- A trained CNN detector (M2).
- Full-dataset cross-generator evaluation and image editing tests (M2/M3, if scope permits).
- Final JPEG-aware augmentation ablation (M3).

## Research caution
The M1 experiment uses 800 carefully selected examples from three Parquet shards, not all 96,000 dataset images. Binary classes were artificially balanced. Exact-caption overlaps were excluded and selected-pixel hashes compared, but these checks do not eliminate all near duplicates or source artifacts. Treat the present results as **pilot feasibility**, not state-of-the-art evidence.
