# Project 2 report (LaTeX)

IEEEtran conference format from the CS-433 template:
[github.com/epfml/ML_course/tree/main/projects/project1/latex-example-paper](https://github.com/epfml/ML_course/tree/main/projects/project1/latex-example-paper)

| File | Content |
| --- | --- |
| `main.tex` | Report: introduction, method, results, ethical risks, AI-usage appendix |
| `literature.bib` | References |
| `figures/data_split.pdf` | Fig. 1, spatial split and capture dates |
| `figures/error_cdf.pdf` | Fig. 2, error CDF of B1, B2, A4, T3, T4 |
| `IEEEtran.cls`, `IEEEtran.bst` | Template files |

The figures are made by `scripts/plot_report_figures.py` from the predictions in `$P2_DATA/results/preds/`
(T4 predictions come from `scripts/run_t4_linreg.py`).

Build with pdflatex:

```bash
cd report
make
```

On the DHLAB machine there is no TeX installation; use tectonic from scratch instead:

```bash
export XDG_CACHE_HOME=/rcp-scratch/students/yijliu/tmp/xdg
/rcp-scratch/students/yijliu/tools/tectonic -X compile main.tex
```

Main text must stay within 4 pages; ethical risks, references and appendix may follow.
