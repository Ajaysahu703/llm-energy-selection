# Prompt-Length-Aware Selection of Model Size and Numerical Precision for Energy-Efficient LLM Inference

Code, derived results, and provenance logs for the article:

> **Prompt-length-aware selection of model size and numerical precision for energy-efficient large language model inference under latency constraints**
>
> Ajay Sahu · Department of Computer Science and Engineering, SRM University-AP, Amaravati 522240, Andhra Pradesh, India
>
> *Scientific Reports* (submitted)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24751398.svg)](https://doi.org/10.5281/zenodo.24751398)

---

## Repository Structure

```
llm-energy-selection/
├── src/                          # All source code
│   ├── tiers.py                  # Tier and option-table definitions (edge/fog/cloud)
│   ├── harness.py                # Trace-driven evaluation harness (vectorised)
│   ├── policies.py               # Decision policies (static, heuristic, proposed)
│   ├── baselines.py              # Baseline implementations (DynamoLLM-adapted, etc.)
│   ├── experiment.py             # Experiment runner
│   ├── aggregate.py              # Result aggregation utilities
│   ├── data_acquisition/         # Data download, cleaning and splitting
│   │   ├── download.sh           # Downloads all datasets (D1–D5)
│   │   ├── provenance.py         # SHA-256 hashing and provenance log
│   │   ├── extract_d3.py         # ML.ENERGY leaderboard data extraction
│   │   ├── clean_traces.py       # Azure and BurstGPT trace cleaning
│   │   └── splits_scenarios.py   # Temporal/cross-trace splits and scenarios
│   ├── calibration/              # Energy-model calibration and validation
│   │   ├── calibrate_d3.py       # GPU energy model (D3, leave-one-model-out)
│   │   ├── validate_d4.py        # CPU energy model validation (D4)
│   │   ├── cpu_microbench.py     # CPU micro-benchmark (tiny GPT)
│   │   ├── dryrun.py             # Harness dry run on one day
│   │   └── calibration_plots.py  # Calibration diagnostic plots
│   ├── experiments/              # Main experiments (run in order 01–08)
│   │   ├── 01_prepare.py         # Prepare experiment inputs
│   │   ├── 02_run.py             # Main runs (5 seeds × scenarios)
│   │   ├── 03_cross_trace.py     # Cross-trace generalisation (D1 → D2)
│   │   ├── 04_uncertainty_oracle.py # Monte Carlo uncertainty + oracle bounds
│   │   ├── 05_statistics.py      # Statistical tests (Wilcoxon, Friedman, bootstrap)
│   │   ├── 06_tables.py          # Generate Tables 2–3
│   │   ├── 07_predictor_calibration.py # Length-predictor calibration check
│   │   └── 08_oracle_tight.py    # Tight oracle-gap analysis
│   ├── comparison/               # Comparative analysis (S6)
│   │   ├── reproduced_methods.py # Reproduced baselines (DynamoLLM, A3C-R2N2, CICS)
│   │   ├── run_comparison.py     # Run all comparisons
│   │   ├── comparison_stats.py   # Statistical tests for comparison
│   │   ├── oracle_tight.py       # Oracle-gap comparison
│   │   ├── table4.py             # Generate Table 4
│   │   └── tableS2.py            # Generate Supplementary Table S2
│   └── figures/                  # All figure-generation code
│       ├── plot_results.py       # Figs. 7–10 (results)
│       ├── drawlib.py            # Shared drawing utilities
│       ├── fig3_taxonomy.py      # Fig. 3 taxonomy (Matplotlib)
│       ├── fig4_architecture.py  # Fig. 4 architecture (Matplotlib)
│       ├── fig5_internal.py      # Fig. 5 internal working (Matplotlib)
│       ├── fig1_conceptual.dot   # Fig. 1 conceptual diagram (Graphviz)
│       ├── fig2_system.dot       # Fig. 2 system model (Graphviz)
│       ├── fig4_architecture.dot # Fig. 4 architecture (Graphviz variant)
│       └── fig6_flow.dot         # Fig. 6 process flow (Graphviz)
├── results/                      # Derived results (reproducible from src/)
│   ├── tables/                   # CSV tables for the manuscript
│   └── statistics.json           # Statistical test outputs (bundled)
├── figures/                      # Publication-ready figures
│   ├── framework/                # Figs. 1–6 (PNG, PDF)
│   ├── results/                  # Figs. 7–10 (PNG, PDF)
│   └── supplementary/            # Figs. S1–S3
├── provenance/                   # Data provenance log, SHA-256 manifest, power-model params
├── manuscript/                   # Manuscript files (Word, PDF, cover letter)
├── sympy_checks/                 # Symbolic verification of all 25 equations
├── requirements.txt              # Python dependencies (pinned versions)
├── LICENSE                       # MIT (code) + CC BY 4.0 (results)
├── CITATION.cff                  # Citation metadata
└── .zenodo.json                  # Zenodo archive metadata
```

## Data

**Raw datasets are not included.** Run the download script to fetch them:

```bash
bash src/data_acquisition/download.sh
```

This downloads:

| ID | Dataset | Licence |
|----|---------|---------|
| D1 | Azure LLM Inference Traces 2023 & 2024 | CC BY 4.0 |
| D2 | BurstGPT | CC BY 4.0 |
| D3 | ML.ENERGY Leaderboard | No licence (analyse in place, not redistributed) |
| D4 | Energy-Languages | No licence (analyse in place, not redistributed) |
| D5 | Our World in Data — Energy | CC BY 4.0 |

D3 and D4 carry no licence file; they are analysed in place and neither they nor per-row derivatives are included in this repository.

## How to Reproduce

**Requirements:** Python ≥ 3.10, CPU only (no GPU needed).

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download datasets
bash src/data_acquisition/download.sh

# 3. Data acquisition and calibration (run in order)
python -I src/data_acquisition/provenance.py
python -I src/data_acquisition/extract_d3.py
python -I src/data_acquisition/clean_traces.py
python -I src/data_acquisition/splits_scenarios.py
python -I src/calibration/calibrate_d3.py
python -I src/calibration/validate_d4.py
python -I src/calibration/cpu_microbench.py
python -I src/calibration/dryrun.py

# 4. Main experiments
python -I src/experiments/01_prepare.py
python -I src/experiments/02_run.py
python -I src/experiments/03_cross_trace.py
python -I src/experiments/04_uncertainty_oracle.py
python -I src/experiments/05_statistics.py
python -I src/experiments/06_tables.py
python -I src/experiments/07_predictor_calibration.py
python -I src/experiments/08_oracle_tight.py

# 5. Comparative analysis
python -I src/comparison/run_comparison.py
python -I src/comparison/comparison_stats.py
python -I src/comparison/oracle_tight.py
python -I src/comparison/table4.py
python -I src/comparison/tableS2.py

# 6. Generate figures
python -I src/figures/plot_results.py
python -I src/figures/fig3_taxonomy.py
python -I src/figures/fig4_architecture.py
python -I src/figures/fig5_internal.py
dot -Tpdf src/figures/fig1_conceptual.dot -o figures/framework/Fig1.pdf
dot -Tpdf src/figures/fig2_system.dot -o figures/framework/Fig2.pdf
dot -Tpdf src/figures/fig6_flow.dot -o figures/framework/Fig6.pdf

# 7. Verify equations (optional)
python -I sympy_checks/verify_equations.py
```

Seeds 0–4 are fixed in the scripts. Energy and carbon values are **modelled**; latency and SLO attainment are **simulated**; decision times are **measured** CPU time. No hardware energy is measured.

## Provenance

Every dataset file is SHA-256 hashed at download time. The provenance log (`provenance/data_provenance_log.csv`) records source URL, commit/version, licence, file size, hash and access date.

## Licence

- **Code:** MIT — see [LICENSE](LICENSE)
- **Derived results** (tables, statistics, figures): CC BY 4.0

EdgeSimPy (GPL-3.0) is used unmodified as an installed dependency and is not redistributed.

## Citation

If you use this code or data, please cite:

```bibtex
@article{sahu2026prompt,
  title   = {Prompt-length-aware selection of model size and numerical
             precision for energy-efficient large language model inference
             under latency constraints},
  author  = {Sahu, Ajay},
  journal = {Scientific Reports},
  year    = {2026},
  note    = {Submitted}
}
```

See also [CITATION.cff](CITATION.cff).

**Archived release:** [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24751398.svg)](https://doi.org/10.5281/zenodo.24751398)

## Contact

Ajay Sahu — Department of Computer Science and Engineering, SRM University-AP, Amaravati 522240, Andhra Pradesh, India

ORCID: [0009-0009-8334-045X](https://orcid.org/0009-0009-8334-045X)
