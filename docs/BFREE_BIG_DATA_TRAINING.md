# E29 — Larger B-Free experiments (no 40 GB extraction)

## Status and scope

B-Free is a **separate** data source from the Defactify M1 pilot. Keep the
M1 metrics and saved checkpoint unchanged. Only work with licensed/research
uses permitted by B-Free. Do not upload raw ZIPs/images or large checkpoints.

B-Free official source: https://grip-unina.github.io/B-Free/
(Guillaro et al., CVPR 2025)

## Local files required

Place these FOUR files in \`DataSet/\`:
- \`COCO_real_512.zip\`
- \`SD2.1_selfconditioned.zip\`
- \`train_list.csv\`
- \`valid_list.csv\`

**No complete extraction is necessary.** The new scripts read images directly
from the ZIP members and only hold selected resized images/features in memory.

First inspect actual ZIP member paths:

\`\`\`powershell
mamba activate e29
python src/inspect_bfree_archives.py --data-dir DataSet
\`\`\`

The scripts only pair images if both ZIP member paths match the same **12-digit
COCO source ID** and the ID is present in official CSV metadata. If indexing
fails or duplicate IDs appear, report the first example paths; don't guess
file mappings. The code has been synthetic-test-validated, but the actual
40 GB dataset filenames have not been independently inspected here.

## Experiment 1: classical DCT, increasing dataset size

Start small to validate ZIP access:

\`\`\`powershell
python src/run_bfree_dct_zip.py --data-dir DataSet --n-train 100 --n-val 80 --n-test 80 --out-dir results/bfree_smoke
\`\`\`

Then train on 1,000 image **pairs** (2,000 training images), with a fixed
validation subset of 400 pairs:

\`\`\`powershell
python src/run_bfree_dct_zip.py --data-dir DataSet --n-train 1000 --n-val 400 --n-test 400 --out-dir results/bfree_dct_1k
\`\`\`

Next run a 5,000-pair classical experiment on the **same validation IDs**:

\`\`\`powershell
python src/run_bfree_dct_zip.py --data-dir DataSet --n-train 5000 --n-val 400 --n-test 400 --out-dir results/bfree_dct_5k
\`\`\`

Both commands train a *new* StandardScaler + LogisticRegression on clean
8x8 DCT image features; save \`bfree_dct_logreg.joblib\`,
\`experiment.json\`, \`manifest.csv\`, \`metrics.csv\`, \`accuracy_vs_qf.png\`.

The scripts deliberately **do not evaluate the reserved test split** by
default, so we can select models using validation scores only. Validation
IDs are fixed by seed and n-val, even if n-train increases. Only after
method selection should \`--evaluate-test\` be used in a final run.

### Why the counts are in pairs

Each source ID contributes two images: one COCO photograph (real) and one
SD2.1 self-conditioned generation (fake). A 5,000-pair training experiment
therefore uses 10,000 images. The 40 GB files are archives, not model
checkpoints or Stable Diffusion weights.

## Experiment 2: learned CNN using the local RTX 3060 Ti

Requires matching CUDA-enabled PyTorch and torchvision packages. In the
activated Mamba environment, install according to
https://pytorch.org/get-started/locally/ and verify:

\`\`\`powershell
python -c "import torch,torchvision; print(torch.__version__,torchvision.__version__,torch.cuda.is_available())"
\`\`\`

For a first lightweight pretrained MobileNetV3-Small (classification head
only, no Stable Diffusion training):

\`\`\`powershell
python src/train_bfree_cnn_zip.py --data-dir DataSet --n-train 2000 --n-val 400 --n-test 400 --epochs 4 --batch-size 16 --out-dir results/bfree_cnn_head
\`\`\`

The best validation-AUC weights are saved in
\`results/bfree_cnn_head/mobilenetv3_small_best.pt\`. The first run may
download torchvision's ImageNet pretrained weights. Use \`--unfreeze-last 2
--lr 0.0001\` in a distinct output folder for limited fine-tuning only
*after* the head-only model works.

Use \`--jpeg-augmentation\` as an optional robustness-training ablation,
not as an assumed improvement. Test clean and QF 95, 75, 50, 30 with the
same held-out image source IDs. For final strict comparison, align DCT
and CNN input resolution and preprocessing choices and document them.

## Why more images do not guarantee better accuracy

The original M1 Defactify test results (66% clean accuracy) and B-Free
validation scores are **not directly comparable**: different data
distributions, sources and held-out partitions. Compare 1k vs 5k B-Free
models on the same B-Free validation set; compare DCT and CNN on the same
held-out B-Free test IDs after model selection. Adding more data may
improve robustness but can also reveal a more challenging true error rate.

### Evaluation safeguards

- B-Free published \`valid_list.csv\` IDs overlap the original train list.
  **All published valid IDs are excluded from fitting and internal val and
  reserved for test.**
- Remaining IDs are shuffled with seed 681; first n-val form internal
  validation, and the next n-train form fitting examples.
- Preserve real/generated pairs in the same split.
- Do not repeatedly tune on the test set.
- ZIP filenames must be verified before accepting ID matches.
- JPEG/source encoding history can be a confounder even with aligned content.
- Use larger validation sets and multiple seeds to estimate uncertainty.
- Check data ZIP integrity separately if downloads may have been interrupted.
- GitHub CI tests use **synthetic diagnostic ZIPs only**, not your real data.
