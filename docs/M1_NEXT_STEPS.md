# M1 — Immediate execution checklist (2026-10-31)

- [ ] Download `train_list.csv` and `valid_list.csv` from official B-Free training_data.
- [ ] Download `COCO_real_512.zip` and `SD2.1_selfconditioned.zip` outside the repository. These are about 21 GB and 20 GB respectively.
- [ ] Check dataset folder names, file IDs, file integrity and source licensing, then sample a small matched set of image pairs.
- [ ] Preserve the underlying COCO IDs and original train/validation boundaries. Related real/generated variations must never cross splits. Set aside a held-out test subset from source IDs before evaluating.
- [ ] Run a classical DCT-feature + logistic-regression detector on an actual train/test split.
- [ ] Evaluate the fixed detector on the same held-out images at clean and multiple JPEG quality factors (e.g. 95, 75, 50, 30).
- [ ] Record accuracy, balanced accuracy, F1, ROC-AUC, confusion matrices, sample sizes, provenance, preprocessing and any limitations.
- [ ] Complete official `m1_proposal.tex`: problem, ≥4 literature references (≥2 from 2023–2026), dataset, baseline, feasibility, compute, roles, MVP/stretch, risks, and authentic pilot results.
- [ ] Compile PDF, check citation links, give instructor access to repository, verify deadline and submit.

**Never report placeholder/synthetic test outputs as academic evidence.**

Suggested local environment:

```powershell
mamba create -n e29 python=3.11 -y
mamba activate e29
python -m pip install -r requirements.txt
python -c "import numpy, scipy, sklearn, PIL; print('Classical pipeline dependencies OK')"
```

Torch/CUDA is only needed later for M2 learned CNN training.
