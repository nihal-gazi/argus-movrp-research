# Manuscript (IEEE format)

**Global Edge Attention and Probabilistic Clustering for Multi-Drone Truck Routing**
Ayushman Bhattacharya, Nihal Gazi

The manuscript uses the IEEE conference class (`IEEEtran`, two-column), with author blocks showing
name, affiliation and e-mail under the title. For an IEEE Transactions submission, change the
class option to `[journal]` and move the affiliations into a `\thanks{}` footnote, which is the
journal convention.

## Layout

| Path | Content |
|---|---|
| `main.tex` | Master document: class, packages, author block, macros (`\ag`, `\bbt`, ...) |
| `sections/00_abstract.tex` | Abstract (≤ 250 words) and IEEE index terms |
| `sections/01_introduction.tex` … `05_conclusion.tex` | Sections I–V |
| `references.bib` | 25 entries, each checked against Crossref/OpenAlex (Dec 2026) |
| `figures/` | Six figures as vector PDF (used by LaTeX) and 300-DPI PNG |
| `tables/` | Numeric dumps that the tables were transcribed from |
| `scripts/` | `build_paper_figures.py`, `export_verified_tables.py` |

## Build

```bash
latexmk -pdf main.tex        # or: pdflatex main && bibtex main && pdflatex main && pdflatex main
```

Requires a TeX Live installation with `IEEEtran`, `algorithms` and `algorithmicx`
(`texlive-publishers` and `texlive-science` on Debian/Ubuntu). CI rebuilds the PDF on every
change under `paper/` (see `.github/workflows/paper.yml`).

## Writing conventions

- Passive voice, past tense for experiments, present tense for what the tables and figures show.
- References are numbered in order of first citation (`IEEEtran.bst`); every figure, table,
  algorithm and numbered equation is referenced in the text.
- Method names are set in roman type through the macros in `main.tex`; do not use `\texttt`
  for them. Code identifiers do not appear in the manuscript.
- Every number in the text must match `results/*.json` or `paper/tables/`.
