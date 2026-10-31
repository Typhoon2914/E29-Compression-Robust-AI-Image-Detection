# Milestone 1 — LaTeX source

- `m1_project29_measured.tex` — the complete editable proposal, measured pilot results and **self-contained TikZ/PGFPlots figures**.
- `references.bib` — required BibTeX bibliography source.

**No PNG figures are required by this revised source. No compiled PDFs have been committed.**

To compile locally from this folder, either run:

```powershell
latexmk -pdf -interaction=nonstopmode -halt-on-error m1_project29_measured.tex
```

Or explicitly run the full bibliography sequence:

```powershell
pdflatex m1_project29_measured.tex
bibtex m1_project29_measured
pdflatex m1_project29_measured.tex
pdflatex m1_project29_measured.tex
```

The first LaTeX pass can show undefined citations; successful BibTeX and subsequent LaTeX passes resolve them. If latexmk previously failed due to missing PNGs, clean auxiliary output and rerun. PGFPlots and TikZ are standard LaTeX packages that should be installed in your TeX distribution.

The compiler may generate a PDF locally for LMS submission, but **do not commit compiled PDFs under `tex/`**. The revised figures are rendered directly from their LaTeX source. The repository's ignore rules prevent committing PDFs under this folder.

Before submission, confirm actual team contributions, dataset rights, citations and that numeric tables match local `results/defactify_pilot/metrics.csv`. The instructor must have access to the private repository if required.

The self-contained revised source was locally compiled with latexmk and BibTeX-compatible processing; output was seven pages, with no missing figure or unresolved citation errors.

CI check: the M1 PDF build is validated by `.github/workflows/build-m1-latex.yml`; the generated PDF is retained as a workflow artifact, not committed.

Verification note: the GitHub Actions check compiles the self-contained M1 source and validates PDF readability; PDFs remain workflow artifacts.
