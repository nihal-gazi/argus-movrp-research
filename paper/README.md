# Manuscript (Elsevier JNCA format)

**Probabilistic Edge Embeddings for Warm-Starting Truck–Multi-Drone Routing**
Nihal Gazi, Ayushman Bhattacharya, Debasree Sarkar, Goutam Saha, Saubhagya Kunti

The manuscript targets the *Journal of Network and Computer Applications* (Elsevier) and uses the
`elsarticle` class in the double-column `5p` layout. The front matter (title, authors, affiliations,
abstract, keywords) is in `main.tex`. Highlights for the submission system are in `highlights.txt`.

## Layout

| Path | Content |
|---|---|
| `main.tex` | Master document: class, front matter with abstract (≤ 250 words, no numbers) and keywords, macros (`\ag`, `\bbt`, ...) |
| `highlights.txt` | 3–5 highlights (≤ 85 characters each) for the Elsevier submission form |
| `sections/01_introduction.tex` … `05_conclusion.tex` | Sections 1–5 |
| `references.bib` | 25 entries, each checked against Crossref/OpenAlex (Dec 2026) |
| `figures/` | Six figures as vector PDF (used by LaTeX) and 300-DPI PNG |
| `tables/` | Numeric dumps that the tables were transcribed from |
| `scripts/` | `build_paper_figures.py`, `export_verified_tables.py` |

## Build

```bash
latexmk -pdf main.tex        # or: pdflatex main && bibtex main && pdflatex main && pdflatex main
```

Requires a TeX Live installation with `elsarticle`, `algorithms` and `algorithmicx`
(`texlive-publishers` and `texlive-science` on Debian/Ubuntu). CI rebuilds the PDF on every
change under `paper/` (see `.github/workflows/paper.yml`).

## Writing conventions

- Follow the professor's rules: an abstract with no numbers, written in the past tense; an introduction and literature survey in the past tense, newest work first;
  soft comparative claims in the results ("appears to"); numbers and percentage improvements in the conclusion; limitations phrased as future research.
- Plain, readable sentences; past tense for experiments, present tense for what the tables and figures show.
- References are numbered in order of first citation (`elsarticle-num.bst`), at most 25; every figure, table,
  algorithm and numbered equation is referenced in the text.
- Method names are set in roman type through the macros in `main.tex`; do not use `\texttt`
  for them. Code identifiers do not appear in the manuscript.
- Every number in the text must match `results/*.json` or `paper/tables/`.
