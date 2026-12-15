# Physics-normalised detection of PV partial shading across two tropical datasets

Supplementary material (code, derived data, results and figures) for a study on shading detection in photovoltaic (PV) systems. The study asks whether normalising electrical measurements by a **site-specific healthy reference** makes shading detectors transferable between two experimentally different tropical datasets:

| Dataset | Nature | Link |
|---|---|---|
| **PPGEN-SILVA2020** (Brazil) | Controlled experiment, 6-panel string, 100 kS/s windows, shading of each panel | [Mendeley Data, doi:10.17632/g6m3pbh5kw.1](https://data.mendeley.com/datasets/g6m3pbh5kw/1) |
| **La Réunion rooftop plant** | Real 4 kW plant, two lines, labelled shading on one line | [Data in Brief, doi:10.1016/j.dib.2022.108723](https://doi.org/10.1016/j.dib.2022.108723) · [Zenodo, doi:10.5281/zenodo.7157424](https://doi.org/10.5281/zenodo.7157424) |

Full descriptions, licences and the audit of both datasets are in [`docs/DATASETS.md`](docs/DATASETS.md).

> **Revision (protocol v2).** The analysis was revised after peer review: disjoint calibration/test sets, per-fold reference refitting, MLP in all experiments, baselines, calibration-size sensitivity, other faults, extended robustness. See [`docs/REVISION_NOTES.md`](docs/REVISION_NOTES.md). The first-submission code is available in the git history.

## What is in this repository

```
├── src/                     analysis code (Python)
├── data/
│   ├── raw/                 (empty) place the original third-party files here if you want to regenerate the derived data
│   └── derived/             small derived tables used by the analysis (see docs/DATA_DICTIONARY.md)
├── results/                 JSON results, supplementary tables (CSV), logs
├── figures/                 all figures, PNG (300 dpi) and PDF
├── docs/                    datasets, methods, data dictionary, reproducibility, limitations, supplementary tables
├── tests/check_key_numbers.py   checks that the main numbers are reproduced
├── Makefile · requirements.txt · LICENSE · CITATION.cff
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
make all          # prepare data -> analyses -> figures -> tables -> check
```

Without `make`, run in this order: `src/prepare_reunion.py`, `src/run_main.py`, `src/run_baselines.py`, `src/run_calibration.py`, `src/run_faults.py`, `src/run_robustness.py`, `src/localisation_ci.py`, `src/run_extra.py`, `src/make_figures.py`, `src/make_supplementary_tables.py`, `tests/check_key_numbers.py`. Details and expected outputs: [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

## Scripts

| Script | Purpose |
|---|---|
| `src/audit_extract_ppgen.py` | Run locally on the 20 raw Brazilian CSV files: audits row counts, cycles, ranges, and writes the window-level features (`ppgen_windows.csv`) and an audit report |
| `src/extract_ppgen_spectral.py` | Optional second pass on the raw Brazilian files: spectral features and a raw-waveform subsample for the localisation question (not used for the reported results) |
| `src/prepare_reunion.py` | Applies the quality control to the hourly La Réunion table and writes `reunion_hourly_qc.csv` |
| `src/common.py` | Data loading, independent calibration/test sets, site-specific healthy reference (with intercept), models, fast metrics and the shared block bootstrap |
| `src/run_main.py` | Within-site detection, cross-site transfer in both directions (corrected protocol), paired comparisons with Holm, equivalence analysis, reference errors, intercept and label-criterion sensitivity, SHAP, cost |
| `src/run_baselines.py` | Performance-ratio indicator and relative-loss thresholds versus learned detectors (precision, recall, F1, PR-AUC, FPR); autocorrelation and bootstrap block-size analysis |
| `src/run_calibration.py` | Sensitivity to the amount of healthy calibration data of the target site |
| `src/run_faults.py` | Specificity against short circuits and arcs (flag rates, AUC, four-class classifier) |
| `src/run_robustness.py` | Robustness to irradiance and temperature errors (random, bias, missing, bias in calibration and test), three settings |
| `src/localisation_ci.py` | Panel localisation with block-bootstrap intervals and stratified permutation tests (Holm) |
| `src/run_extra.py` | Feature signatures by condition, severity, dataset facts |
| `src/make_figures.py` | All figures |
| `src/make_supplementary_tables.py` | Supplementary tables S1–S16 (`docs/SUPPLEMENTARY_TABLES.md`, `results/tables/*.csv`) |

## Main results reproduced by the code

| Quantity | Value |
|---|---|
| Within-site detection AUC (Brazil / La Réunion, all models and feature sets) | 0.935–0.986 / 0.903–0.989 |
| XGBoost on raw variables, Brazil → La Réunion / La Réunion → Brazil (AUC) | 0.497 / 0.459 |
| XGBoost on normalised features, same directions (AUC) | 0.974 / 0.865 |
| Paired AUC gain from normalisation (Holm-adjusted p) | 0.476 / 0.406 (0.003 / 0.003) |
| Relative-loss threshold vs performance-ratio indicator, Brazil (ΔAUC) | 0.077 |
| Full vs partial shading, relative loss alone (AUC) | 0.991 |
| Short-circuit windows flagged as shading (normalised detectors) | 100% |
| Healthy hours needed for a ≈1% false-positive threshold (La Réunion) | ≈100 |
| Panel localisation from window-level features (balanced accuracy; chance = 0.167) | 0.14–0.19 |

The sample sizes behind these numbers are small at La Réunion (80 shaded hours, 17 independent episodes); see [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md).

## Data licences and attribution

The code is under the MIT licence; figures and documentation under CC BY 4.0. **The data are third-party**: the original raw files are not redistributed here. `data/derived/` contains only small summary tables computed from them, provided for reproducibility. Please cite the original datasets (see `docs/DATASETS.md`) whenever you use these derived tables, and check the licence of each source.

## Contact

Corresponding author: ssteyve@ltsa-univ-dla.cm — Laboratory of Technology and Applied Sciences, University of Douala, Cameroon.
