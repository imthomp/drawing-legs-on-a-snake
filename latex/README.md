# Paper source

The current paper is `main.tex`.

## What to edit

| File | Contents |
|---|---|
| `main.tex` | The paper: all sections except §8 |
| `sec_human.tex` | §8 Human Evaluation (shows a placeholder until `results/human_eval.json` exists) |
| `custom.bib` | Bibliography |

## Generated: do not edit by hand

`macros.tex`, `table_*.tex`, `appendix_tables.tex`, `examples_table.tex`

These are written by `scripts/generate_macros_v2.py`, which reads `results/ssot.json`. Every number in the paper is a
macro from `macros.tex`. To change a number or a table, change the generator or the results, then rerun it.
`scripts/check_hardcoded.py` must report 0 numeric literals.

Figures in use: `figures/fewshot_judge.pdf` (from `src/plot_fewshot.py`) and `figures/v2_erasure.pdf`.

## Other

- `acl.sty`, `acl_natbib.bst`: ACL template.
- `latexmkrc`: XeLaTeX, with all output in `build/`.
- `archive/`: earlier drafts (`main_v2_short.tex`, `main_v3_short.tex`, `main_v4_long.tex`, `main_long.tex`,
  `main_pre_restructure.tex`). Not used; kept for reference.
- `figures/archive/`: figures no longer in the paper.
- `build/`: everything LaTeX produces (gitignored, safe to delete).

## Building (run `module load texlive/2024` first)

| Command (from the repo root) | Output |
|---|---|
| `cd latex && latexmk main.tex` | `latex/build/main.pdf` (ARR style, quick check) |
| `bash scripts/build_versions.sh` | `latex/build/paper_arr.pdf` (anonymous) and `latex/build/paper_arxiv.pdf` (preprint) |
| `bash scripts/arxiv_package.sh` (after `build_versions.sh`) | `latex/build/arxiv_src.tar.gz` and `latex/build/arxiv_check.pdf` |

`build_versions.sh` takes `ARR_URL` and `ARXIV_URL` for the code link; without them the link shows as PENDING.
The arXiv package swaps the XeLaTeX preamble for pdfLaTeX (times + CJKutf8), because arXiv compiles with pdfLaTeX.
