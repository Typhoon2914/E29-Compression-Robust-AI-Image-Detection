# Milestone 1 — LaTeX source

The editable source of the prepared seven-page M1 report is:

- `m1_project29_measured.tex` — complete proposal and real pilot results
- `references.bib` — BibTeX references
- `figures/project29_pipeline.png` — project workflow diagram
- `figures/m1_robustness_plot.png` — M1 baseline graph

**No compiled PDF is committed in this directory.**

The two figures are part of the source-only package provided separately to the project team. Place those PNG files into `figures/` before compiling this document. Images in `figures/` are illustration/plot assets, **not raw dataset photographs**.

To compile locally from this directory (with a TeX distribution installed):

```powershell
pdflatex m1_project29_measured.tex
bibtex m1_project29_measured
pdflatex m1_project29_measured.tex
pdflatex m1_project29_measured.tex
```

The compiler generates a local PDF for submission, but **do not commit compiled PDFs under `tex/`**. If your instructor requests the PDF separately, submit it through the required course platform.

Before submission, confirm the proposed roles with all members; verify citations, source image rights and dataset attribution; compare numeric tables against your local `results/defactify_pilot/metrics.csv`; confirm the deadline and instructor access to this private repository.
