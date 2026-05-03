# London measles SEIR POMP: school-term vs Fourier seasonality

Likelihood-based comparison of two seasonal specifications for **weekly measles notifications in London (1950–1963)** within a stochastic **SEIR partially observed Markov process (POMP)** implemented in **pypomp** (Python / JAX).  
**Conclusion:** the standard **school-term step forcing** outperforms a **six-coefficient Fourier basis** on marginal log-likelihood and AIC under the estimation protocol used here; optimizing the Fourier model required freezing non-seasonal parameters after joint iterated filtering caused particle-filter collapse.

---

## TL;DR — main quantitative outcome

| | Model A (school-term, `model_001b`) | Model B (Fourier basis) |
|---|:---:|:---:|
| **Parameters** | 13 | 18 (+5 seasonal coefficients vs one amplitude) |
| **Marginal log-likelihood** ℓ | **−3830.74 ± 0.34** | −3855.66 ± 0.65 |
| **Particle filter** | *J* = 5000, 10 replicates | same |
| **Δℓ (B − A)** | — | ≈ −25 (favours A) |
| **ΔAIC** (nominal, df = 5) | — | ≈ **+59.8** (favours A) |

Values above match the committed **`results/results7.json`** and the rendered report. Model B’s seasonal parameters were optimized while **epidemic parameters were fixed** at the published London MLE shipped with pypomp (see *Limitations*).

---

## Scientific question

Pre-vaccination measles in London shows a strong **biennial** outbreak pattern. The usual mechanistic story ties transmission seasonality to **school terms** (piecewise calendar-driven forcing). An alternative is to let the data choose a **smooth annual cycle** via a **Fourier basis** on the log seasonal multiplier—similar in spirit to flexible seasonality used elsewhere in pypomp, but here implemented with **explicit sin/cos harmonics** (not a penalized smoothing spline).

**Question:** does the London series support seasonal structure **beyond** fixed school-term windows, or is school-term forcing adequate?

---

## Models

- **Model A — baseline**  
  pypomp **`model_001b`**: stochastic SEIR with the package’s observation process for reported counts; seasonal transmission enters through a **school-term step multiplier** controlled by a single **amplitude** parameter.

- **Model B — Fourier seasonality**  
  Same transition and observation structure as Model A, but **`model_spline.py`** replaces the step function with  
  \(\text{seas}_t = \exp(\ell_t)\), where \(\ell_t\) is a **six-term** trigonometric polynomial (fundamental + first two harmonics). **Six coefficients** replace the single amplitude → **18 parameters** vs **13**.

Initialization for Model B fits the Fourier coefficients so \(\exp(\ell_t)\) **approximates** the school-term multiplier at the baseline parameter vector, then **IF2** searches from there.

---

## Inference and computation

1. **Marginal likelihood** \(\ell(\theta) = \log p(y_{1:T}\mid\theta)\) via **bootstrap particle filtering** (plug-and-play).
2. **IF2** (iterated filtering) for optimization on the Fourier coefficients.
3. **Diagnostics:** Monte Carlo SE across filter replicates; **one-dimensional likelihood slices** along Fourier coefficients to confirm identifiability and guide staged optimization; progression from random multi-start search to **slice-informed** targeted runs.
4. **Hardware:** heavy runs used **GPU-backed JAX** (vectorized particles); example batch metadata is typical of an **Slurm + NVIDIA** HPC environment (see **`hpc/submit_final.sh`**).

**Important numerical behavior:** **joint IF2 on all 18 parameters** led to **particle filter collapse** (extremely large SE), interpreted as epidemic parameters drifting into regions with unstable dynamics. The reported Model B likelihoods use **epidemic parameters fixed** at the published baseline while **only the six Fourier coefficients** are optimized—so \(\ell_B\) is **not** a full joint Model B MLE. The report discusses this explicitly.

---

## Repository layout

```
stats531-london-measles-pomp/
├── README.md
├── .gitignore
│
├── report/                     # Write-up (Quarto → PDF)
│   ├── blinded.qmd             # Full paper: methods, results, discussion, scholarship
│   ├── blinded.pdf             # Rendered submission PDF
│   └── references.bib          # BibTeX sources
│
├── code/
│   ├── model_spline.py         # Model B: Fourier seasonal layer + SEIR POMP wiring
│   ├── last_attempt.py         # Multi-start IF2 with frozen epidemic params (global search stage)
│   ├── targeted_if2.py         # IF2 from regions suggested by 1D likelihood slices
│   ├── final_targeted.py       # Longer refined IF2 from best region; writes results7.json
│   └── precision_eval.py       # High-precision pfilter, slices, auxiliary diagnostics / earlier JSON
│
├── results/                    # Frozen numeric outputs (for tables / reconciliation)
│   ├── results7.json           # Primary final comparison (ℓ_A, ℓ_B, SEs, best θ, LRT-style quantities)
│   ├── results6.json
│   └── results_precision.json
│
├── figures/                    # Exported PNGs from analysis pipelines (exploratory / slides / redundancy with Quarto figures)
│   └── fig_*.png
│
└── hpc/
    └── submit_final.sh         # Example Slurm job (edit partition, account, paths, working directory)
```

Scripts write under a configurable **`OUTDIR`** (default paths like `~/final_out7` in **`final_targeted.py`**). Point **`OUTDIR`** at a writable directory—or into **`results/`** after adjusting filenames inside the scripts—if you want outputs inside this clone.

---

## Dependencies

Approximate stack used for the original work (pin versions in a fresh environment if you need strict reproducibility):

| Component | Role |
|-----------|------|
| **Python 3.11** | Language |
| **pypomp** (~0.4.4.x) | POMP objects, BPF, IF2, `UKMeasles` data accessor |
| **JAX** (~0.9.x) | Accelerated transitions / sampling |
| **NumPy, pandas, SciPy** | Numerics and utilities |
| **Matplotlib** | Offline figures in scripts |
| **Quarto** + **LaTeX** | Render **`report/blinded.qmd`** → PDF |
| **CUDA** (optional but used for large *J*) | GPU particle filter throughput |

Install **`pypomp`** and its prerequisites from upstream instructions; there is no `requirements.txt` in this snapshot.

---

## Reproduce the PDF report

From the **`report/`** directory:

```bash
cd report
quarto render blinded.qmd
```

The `.qmd` executes Python chunks that call **`pypomp`** and pull London measles data through the package API. **Internet may not be required** if data are bundled with your pypomp install—confirm against your environment.

---

## Reproduce or extend the numerical experiments

1. Ensure **JAX sees a GPU** if you mirror the original particle counts (*J* = 2000–5000).
2. Open the desired script in **`code/`** and set **`OUTDIR`** / **`FIGDIR`** to local paths.
3. Run order is **conceptually**: exploratory multi-start (`last_attempt.py`) → slice-guided runs (`targeted_if2.py`) → refined final (`final_targeted.py`); **`precision_eval.py`** supports higher-precision filtering and slice plots.
4. **`model_spline.py`** is imported / referenced when building the Model B `Pomp` object in those drivers—not a standalone CLI.

Expect **long wall times** and cluster-sized jobs for full replication.

---

## Results JSON (`results7.json`)

The primary file includes fields such as:

- **`ll_A`**, **`ll_A_se`** — baseline log-likelihood at published θ  
- **`ll_B_final`**, **`ll_B_final_se`** — Model B at the best θ found under the frozen-epidemic protocol  
- **`best_theta`** — full parameter vector including **`bs1`–`bs6`**  
- **`lrt`**, **`df`**, **`pval`** — mechanical LRT-style quantities; **do not** treat **`pval`** as valid calibration here (models / optimization contexts differ; see the report).

---

## Figures folder

**`figures/`** holds PNG exports from the computational pipelines. The Quarto document also **generates figures inline** when rendered; the folder is useful for quick browsing without re-running LaTeX.

---

## Limitations (read before citing numbers)

- Model B results are **conditional on fixed epidemic parameters**; a **full joint MLE** under Model B was **not** achieved due to IF2 + particle instability.
- Likelihood-ratio **χ² calibration** is **not** claimed; comparisons rely on **Δℓ** and **AIC** as **descriptive** measures under the reported evaluations.
- IF2 objective values during search use **fewer particles** than the final BPF protocol; only the **final pfilter** numbers are used for reporting.

---

## GitHub naming

A clear repository slug is:

**`stats531-london-measles-pomp`**

(shorter alternatives: **`london-measles-seir-pomp`**, **`measles-fourier-pomp`**.)

---

## Course context

This repository preserves a **graduate-level statistical inference / POMP** course project: likelihood-based workflow, particle methods, and careful reporting when optimization is ill-behaved.

---

## Before publishing the repository

If the repo will be **public**, scrub **`hpc/submit_final.sh`** (cluster **account**, **`#SBATCH --mail-user=`**, paths, conda env names) so no institutional identifiers or personal email remain unless intentional.

---

## License and reuse

Course-related work: reuse only in line with **your instructor’s policy** and any **team agreement**. Bibliographic entries for third-party work live in **`report/references.bib`**.
