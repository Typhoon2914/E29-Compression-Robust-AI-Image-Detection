# E29 — Compression-Robust AI-Generated Image Detection

CSE 681 Advanced Digital Image and Video Processing · Fall 2026

## Research question
How do classical 8×8 DCT-statistics features and a learned image detector compare for distinguishing real from AI-generated images as JPEG recompression becomes stronger?

## Milestones
- **M1 (2026-10-31):** four-paper literature survey, dataset provenance/licensing and splits, classical DCT pilot, JPEG-quality evaluation protocol, feasibility, MVP/stretch and contributions.
- **M2:** reproducible classical baseline, pretrained lightweight CNN detector, preliminary comparison across JPEG quality factors.
- **M3:** final held-out comparisons, robustness training/ablation, limitations, source code and final report/demo.

## Datasets
**Current M1 pilot:** [Defactify Image Dataset](https://huggingface.co/datasets/Rajarshi-Roy-research/Defactify_Image_Dataset), with separate Parquet shards for training, validation and testing. Initial local download consists of one shard from each split; class distribution, caption overlaps, model-source composition and usage rights must be checked before drawing conclusions. Inspect with:

```powershell
python src/inspect_defactify.py --root DataSet/Defactify
```

The files are local only and ignored by Git. Check the dataset's author-stated licensing terms before redistribution.

**Optional later dataset:** [B-Free](https://grip-unina.github.io/B-Free/) for COCO real / SD2.1-generated image pairs. Its source CSV files are **not disjoint**: the 10,304 source IDs in `valid_list.csv` all occur in `train_list.csv`. If using B-Free, execute `src/build_bfree_splits.py` and keep related image IDs together.

## Reproducibility and integrity
- Record image counts, COCO IDs, source types, checksum or manifest, random seed, preprocessing and JPEG QFs.
- Fit classifiers only on training images; select thresholds/settings on validation data; report held-out results.
- Generate each compressed variant from the corresponding source image **after** splitting.
- Apply identical JPEG processing to real and generated images.
- Report M1 pilot limitations and possible dataset/source shortcuts.
- Do not put raw images, dataset archives, checkpoints, private data, or unverified experimental results in Git.

## Status
Repository initialized. **Real-data DCT pilot and downloaded dataset have not yet been verified.**
