# E29 — M1 requirement-by-requirement submission audit

**Audit prepared:** 2026-11-02 (post-M1 submission date shown in the report).
**Source of criteria:** \`project-instructions-reduced.md\` (CSE 681 Digital Image Processing — Team Project Instructions, §4, §6.1, §7.1, §9.1–9.4) and \`project-catalog.md\` (Project 29, lines 673–691). These are the attached CSE 681 project documents; the separately attached Introduction to Software Engineering project instructions concern a different course and **do not govern E29**.

**Baseline to audit:** \`reports/M1/tex/m1_project29_measured.tex\` and \`references.bib\`; repository \`src/run_defactify_dct_pilot.py\`, \`src/verify_m1_pilot.py\`, and \`README.md\`. Corrections made in \`research/m2-experiments\`, leaving \`main\` unchanged.

This document is an evidence/requirement check, **not a self-awarded grade**. Instructor/LMS instructions override any assumed packaging or deadline.

## Rubric §7.1 — 100 marks

| Criterion (marks) | Required M1 evidence | Evidence in our submission | Audit | Remaining action |
|---|---|---|---|---|
| Problem motivation and scope (15) | Clear image-processing problem, why useful, course topic | Report §1 explicitly connects JPEG recompression to DCT/frequency-domain transforms; distinguishes real vs fully AI-generated from untested local AI edits | Covered | None unless instructor requires specific course week numbering |
| Literature review (25) | >=4 references; >=2 published 2023–2026; synthesis not just list | Report §2: six sources (2020, 2023, 2023, 2024, 2024, 2025), source comparison table and synthesis; Defactify's 2026 dataset paper additionally cited in §3 | Covered | Team should proofread paper-specific descriptions and verify all metadata |
| Dataset and baseline identification (15) | Public, *correctly licensed* and feasible dataset; real, citable baseline | Report §3: Defactify URL, observed first-shard sizes, balanced 400/200/200 sample, seed 681, generator composition, controls; 133D DCT/logistic baseline with Pontorno et al. reference; measured report §7 | **Partially covered — licensing unresolved** | Do not claim permission; obtain written usage/republication guidance or instructor acceptance of private research-only use. The publicly accessible license could not be confirmed; see \`https://huggingface.co/datasets/Rajarshi-Roy-research/Defactify_Image_Dataset/discussions/4\` |
| Feasibility and compute plan (15) | Compute tier, subsampling, **expected training time per experiment**, nine-week feasibility | Report §5 now includes 8 GB RTX 3060 Ti/CPU plan, four-epoch CNN assumptions, explicit *estimated (not measured)* runtime range table for M1/M2/M3, VRAM fallback, scope | Covered as a **planning estimate** | Benchmark actual CNN time/GPU peak memory at M2 and replace forecasts with measurements |
| Work breakdown and roles (10) | Named contributions for three students across all three milestones | Report §8 names three members; §9 allocates M1/M2/M3 tasks per role, per catalog | **Provisional** | Each student must confirm real ownership and actual work; don't assert unverified contributions |
| Risks, MVP and stretch (10) | At least two substantive mitigated risks; minimal yet valid MVP; stretch only if on track | §5.1 MVP, §5.2 stretch, §6 five risks with mitigation paths | Covered | None beyond verifying plans are realistic |
| Writing and LaTeX (10) | §6.1 source, author-year citations, clean figures/tables, accurate metadata | Standalone LaTeX, natbib \`unsrtnat\`, six related-work references plus dataset citation, measured tables, TikZ/PGFPlots figures, GitHub Actions workflow | Covered subject to updated build | Verify GitHub CI PDF and inspect rendering after new compute table; submit source and generated PDF as instructor/LMS requires |

## Project 29 catalog §29, Milestone 1 deliverable

- [x] Dataset assembled (Defactify M1 pilot selected from train/validation/test shards).
- [ ] **Dataset license documented and verified**: provenance is documented but explicit rights/redistribution permission remains unresolved; do not claim fully licensed.
- [x] Classical 8×8 DCT statistics detector implemented and measured on real images.
- [x] Accuracy across clean/QF95/QF75/QF50/QF30, ROC-AUC, counts and interpretation in report §7.
- [x] M1 deliverable: proposal + classical detector baseline numbers.
- [x] Learned CNN expressly designated **future M2**, not falsely presented as completed M1.
- [x] AI edited-image detection expressly designated **future scope**, not a measured M1 task.

## §9 cross-cutting requirements

- [x] One team repository exists: \`https://github.com/Typhoon2914/E29-Compression-Robust-AI-Image-Detection\`.
- [x] \`README.md\` and \`requirements.txt\` exist; seed 681 and run instructions in source/report.
- [ ] **Exact environment versions**: current \`requirements.txt\` has *ranges*, not exact pins. On the \`e29\` environment used for M1, export real installed versions with:
  \`\`\`powershell
  python -m pip freeze > reports/M1/environment_m1.lock.txt
  python --version
  \`\`\`
  Then inspect the generated file for sensitive local paths/editable dependencies, confirm versions and commit the **sanitized** lock file on the research branch. Do not invent or copy CI versions as a substitute for the measured local environment.
- [x] AI usage disclosure added to LaTeX §9, explicitly distinguishing scaffolding/editing from locally executed experiment outputs.
- [x] No raw datasets or 40GB archives committed.
- [ ] Confirm private repo access for instructors/TAs. Do not assume they can view a private GitHub link.
- [ ] Verify LMS/instructor's exact M1 submission route, deadline and filename; none is specified as a mandated pattern in the supplied generic M1 rubric. The draft report date reads 31 October 2026; confirm against actual LMS.
- [ ] Human proofread and approval from all three students; confirm contributions match reality.
- [ ] Compile the **updated** LaTeX with BibTeX (or GitHub Actions), download PDF and visually review tables/figures. Source and PDF must be supplied via the actual LMS submission path, not merely a GitHub link if PDF required.

## Measured feasibility evidence (not forecasts)

M1 Defactify held-out test on 200 images:
- Clean accuracy 0.660, ROC-AUC 0.760.
- QF95 accuracy 0.695, AUC 0.746.
- QF75 accuracy 0.555, AUC 0.678.
- QF50 accuracy 0.585, AUC 0.675.
- QF30 accuracy 0.605, AUC 0.644.

Do not claim accuracy decreases monotonically as QF decreases: it does not. No Defactify M1 **wall-clock training time** was recorded before that report.

Subsequent B-Free experiments (Nov 1) produced 93.79 sec for 1,000 pairs and 264.66 sec for 5,000 pairs; these are measured total experiment durations for a **different dataset** and are **not** retroactively presented as M1 Defactify measurements.

## What is NOT required in M1 (§4, §29)

- Completed learned detector or CNN checkpoint (M2).
- Full real vs generated vs edited classification (not yet implemented; scope extension).
- Large-sample multi-generator comparative accuracy, robustness augmentation ablations, SOTA matching or full final test analysis (M2/M3).
- Final presentation/demo and peer evaluation (M3).
- A new figure showing a hypothetical method as if it has already produced results.

## Submission gate

**Technically complete, but not administrative/rights complete.** After updated PDF CI passes, the remaining non-automatable tasks are (1) actual dataset-use rights clarification, (2) team contribution confirmations, (3) accurate environment lock generated on the local run machine, (4) repository/LMS access and instructions, and (5) visually reviewed submitted PDF.

Do **not** mark these as finished without real evidence.
