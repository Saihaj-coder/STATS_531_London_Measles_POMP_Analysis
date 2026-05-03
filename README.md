# London measles SEIR POMP: school-term vs Fourier seasonality

Comparison of **school-term step forcing** (baseline) vs a **six-coefficient Fourier basis** on seasonal transmission for weekly London measles (1950–1963), fit as a stochastic **SEIR POMP** in **pypomp**. Marginal likelihoods favor the school-term model; fitting the Fourier specification required fixing non-seasonal parameters after joint IF2 caused particle-filter collapse.

## Results (primary run)

| | Model A (`model_001b`) | Model B (Fourier, `model_spline.py`) |
|---|:---:|:---:|
| Parameters | 13 | 18 |
| ℓ (*J* = 5000, 10 reps) | **−3830.74 ± 0.34** | −3855.66 ± 0.65 |
| Δℓ (B − A) | — | ≈ −25 |
| ΔAIC (nominal df = 5) | — | ≈ **+59.8** (favours A) |

Matches **`results/results7.json`**. Model B used **fixed epidemic parameters** at the baseline shipped with pypomp; only Fourier coefficients were optimized (see **Limitations**).

## Models

- **A:** `model_001b` — school-term multiplier + single amplitude.  
- **B:** same SEIR and observation map; \(\text{seas}_t=\exp(\ell_t)\) with six sin/cos harmonics (18 parameters). Initialized so \(\exp(\ell_t)\) approximates the school-term curve at the baseline θ, then **IF2**.

## Methods

Bootstrap particle filter for \(\ell(\theta)\); **IF2** for the Fourier coefficients; SE across replicates; **1D likelihood slices** to guide staged optimization. Heavy runs used **JAX** on **GPU**; **`hpc/submit_final.sh`** is an example Slurm job.

## Repository

```
stats531-london-measles-pomp/
├── report/           blinded.qmd, blinded.pdf, references.bib
├── code/             model_spline.py, last_attempt.py, targeted_if2.py,
│                     final_targeted.py → writes results7.json; precision_eval.py
├── results/          results7.json (primary), results6.json, results_precision.json
├── figures/          PNG exports from scripts (Quarto also builds figures)
├── hpc/              submit_final.sh
└── README.md, .gitignore
```

Scripts use **`OUTDIR`** near the top of each file (defaults like `~/final_out7`); change it before running.

## Dependencies

Python 3.11, **pypomp** (~0.4.4.x), **JAX** (~0.9.x), NumPy/pandas/SciPy/Matplotlib, **Quarto** + LaTeX for the PDF. No `requirements.txt`; install from upstream docs.

## Reproduce

```bash
cd report && quarto render blinded.qmd
```

Re-running **`code/`** scripts expects a GPU for large *J* and long wall times; run order is roughly `last_attempt.py` → `targeted_if2.py` → `final_targeted.py`; **`model_spline.py`** is used when constructing Model B, not as a standalone entrypoint.

**`results7.json`:** contains ℓ, SEs, **`best_theta`** (including **`bs1`–`bs6`**), and mechanical **`lrt` / `pval`** — **do not** treat **`pval`** as a calibrated hypothesis test.

## Limitations

- ℓ\_B is **not** a full joint Model B MLE (epidemic parameters fixed).  
- Δℓ and AIC are **descriptive** here; standard LRT χ² calibration is **not** claimed.  
- IF2 uses fewer particles than final BPF; reported numbers use the **final pfilter** runs only.

## Public repo / reuse

Scrub **`hpc/submit_final.sh`** (account, `#SBATCH --mail-user`, paths) before publishing. Course-related project — reuse per instructor policy. Third-party citations: **`report/references.bib`**.
