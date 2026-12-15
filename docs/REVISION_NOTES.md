# Revision notes (protocol v2)

This note lists what changed in the code and the results after peer review. Numbers refer to the revised manuscript.

| Reviewer 2 point | Change | Where |
|---|---|---|
| 1 Novelty, baselines | Performance-ratio indicator and thresholds on the relative loss added as baselines | `run_baselines.py`, Table 8 |
| 2 Data leakage | The Brazilian reference is fitted on the healthy windows of the first 70% of cycles; **every Brazilian test set is the last 30% of the cycles** (282 healthy windows), so no calibration window is a test sample. The Réunion reference is **refitted in every leave-fault-day-out fold** (day ± 1 excluded) | `common.py`, `run_main.py` |
| 3 Calibration size, errors, equations | Healthy-reference errors on independent samples (Table 4); sensitivity to the number of healthy calibration samples (Fig. 6); Eqs. (1)–(2) now written with the intercept that `LinearRegression` fits; a no-intercept variant is reported as a sensitivity check | `run_main.py`, `run_calibration.py` |
| 4 Labels, alignment, metrics, other faults | Hourly label criterion and cycle alignment documented (Section 3); precision, recall, F1, PR-AUC, FPR added; shading versus short circuit and arc evaluated | `run_baselines.py`, `run_faults.py` |
| 5 Statistics | B = 2,000; block lengths justified by autocorrelation (5 cycles, 3 days); p-value procedure stated; equivalence testing (±0.03, 90% interval) replaces "indistinguishable"; MLP completed in all tables; localisation CIs and stratified permutation tests | `common.py`, `run_baselines.py`, `localisation_ci.py` |
| 6 Robustness | Three settings; irradiance and temperature independent; additive temperature errors; gain bias and offset; 30 realisations; bias in calibration and test; threshold-rule FPR and recall | `run_robustness.py`, Figs. 9–10 |

## Effect of the corrections
* Réunion → Brazil, XGBoost on normalised features: AUC 0.915 → 0.865 (95% CI 0.792–0.929) when the test set excludes the calibration windows; logistic regression on the relative loss: 0.958 → 0.946; raw XGBoost: 0.472 → 0.459.
* Brazil → Réunion and within-site conclusions are unchanged (0.974; within Réunion XGBoost normalised 0.982).
* Bootstrap: B = 400 → 2,000; Réunion blocks 1 day → 3 days.
* The first-submission protocol is kept for the record in `results/main.json` (`D_old_protocol_auc`).

## Removed scripts
`detect_transfer.py`, `extra_analyses.py` and `feasibility_localisation.py` of the first submission are replaced by the scripts above (they remain in the git history).
