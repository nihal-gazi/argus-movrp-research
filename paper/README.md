# Elsevier Double-Column Manuscript Package (`ARGUS-Global + BB2-ALNS`)

Self-contained directory ready for academic review, Overleaf upload, and automated reproduction.

## Structure
- `main.tex` — Elsevier `elsarticle` (`5p,twocolumn`) master document
- `sections/` — Modular sections (`01_introduction.tex`, `02_literature_review.tex`, `03_methodology.tex`, `04_results_discussion.tex`, `05_conclusion.tex`)
- `references.bib` — 24 CrossRef/OpenAlex-verified BibTeX entries
- `figures/` — 6 publication-grade figures (`.pdf` vector graphics + 300-DPI `.png`)
- `tables/` — Verified numerical summary dump (`verified_tables_dump.txt`) and verified instance stats (`fig2_verified_case.json`)
- `scripts/` — `build_paper_figures.py` and `export_verified_tables.py`
- `main.pdf` — Compiled double-column Elsevier PDF

## Recompiling
```bash
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```
