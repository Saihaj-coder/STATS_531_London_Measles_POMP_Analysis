# stats531-london-measles-pomp

STATS/DATASCI 531 final project: comparing **school-term seasonal forcing** vs **Fourier-basis seasonality** in a stochastic SEIR **partially observed Markov process (POMP)** for **London measles** (1950–1963), using **pypomp** (bootstrap particle filter, IF2).

## Repository layout

```
stats531-london-measles-pomp/
├── README.md                 ← this file
├── report/                   ← Quarto write-up + bibliography + rendered PDF
│   ├── blinded.qmd
│   ├── blinded.pdf
│   └── references.bib
├── code/                     ← Analysis scripts (GPU/HPC-oriented)
│   ├── model_spline.py       Fourier seasonal specification (Model B)
│   ├── final_targeted.py     Final targeted pipeline → writes results7.json when run
│   ├── precision_eval.py
│   ├── targeted_if2.py
│   └── last_attempt.py
├── results/                  ← Committed JSON outputs used in the paper tables/text
│   ├── results7.json
│   ├── results6.json
│   └── results_precision.json
├── figures/                  ← Exported PNGs (also reproducible from Quarto chunks)
├── hpc/
│   └── submit_final.sh       Example Great Lakes batch script (edit account, paths, email)
└── .gitignore
```

Naming note: use **`stats531-london-measles-pomp`** as the **GitHub repository name** (short, lowercase-with-hyphens, describes data + method).

## Quick read

Open **`report/blinded.pdf`** for the full write-up. The Quarto source is **`report/blinded.qmd`** with citations in **`report/references.bib`**.

## Re-render the report (optional)

From the `report/` folder (requires [Quarto](https://quarto.org/), LaTeX for PDF, and the Python deps used in the `.qmd` chunks):

```bash
cd report
quarto render blinded.qmd
```

Chunks call **`pypomp`** and download/use bundled measles data via the package API.

## Re-run computations

Scripts under **`code/`** assume a GPU-capable JAX stack and may point **`OUTDIR`** at machine-specific paths (e.g. `~/final_out7`). Before running:

1. Install **`pypomp`** and dependencies per their docs / your course environment.
2. Edit **`OUTDIR`** (and `FIGDIR`) near the top of each script if you want outputs under this repo (e.g. copy JSON into **`results/`** after a successful run).

The checked-in **`results/*.json`** files match the numbers summarized in the report.

## License / reuse

Course project materials—reuse only in line with your instructor’s policy and team agreements.

## Before making the repo public

Review **`hpc/submit_final.sh`**: it may contain a cluster account line and **`#SBATCH --mail-user=`**. Replace or remove email/account details if you do not want them on GitHub.
