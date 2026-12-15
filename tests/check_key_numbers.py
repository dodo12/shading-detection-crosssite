"""Smoke test: the main numbers reported in the revised manuscript must be reproduced (tolerance 1e-3). Run after `make analysis`."""
import json, os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..')); RES = os.path.join(ROOT, 'results')
M = json.load(open(f'{RES}/main.json')); B = json.load(open(f'{RES}/baselines.json')); X = json.load(open(f'{RES}/extra.json')); F = json.load(open(f'{RES}/fault_discrimination.json')); C = json.load(open(f'{RES}/calibration_sensitivity.json'))
RAW, NRM, LOS = 'raw (G,T,V,I,P)', 'physics-normalised (loss,Vrel,Irel)', 'loss only'
expected = {
    'Brazil examples with G>=300': (X['facts']['brazil_G300'], 12660), 'Brazil independent healthy test windows': (X['facts']['brazil_test_healthy'], 282),
    'Réunion shaded hours (G>=300)': (X['facts']['reunion_pos'], 80), 'Réunion independent healthy hours': (X['facts']['reunion_test_neg'], 616),
    'XGBoost raw, Brazil->Réunion AUC': (M['C_brazil_to_reunion'][f'xgb | {RAW}']['auc'], 0.497), 'XGBoost normalised, Brazil->Réunion AUC': (M['C_brazil_to_reunion'][f'xgb | {NRM}']['auc'], 0.974),
    'XGBoost raw, Réunion->Brazil AUC (independent test split)': (M['D_reunion_to_brazil'][f'xgb | {RAW}']['auc'], 0.459), 'XGBoost normalised, Réunion->Brazil AUC (independent test split)': (M['D_reunion_to_brazil'][f'xgb | {NRM}']['auc'], 0.865),
    'Logistic loss only, Réunion->Brazil AUC': (M['D_reunion_to_brazil'][f'logreg | {LOS}']['auc'], 0.946), 'Within Réunion, XGBoost normalised AUC': (M['B_within_reunion'][f'xgb | {NRM}']['auc'], 0.982),
    'Paired dAUC B->R (normalised - raw)': (M['paired_holm']['XGBoost, Brazil → Réunion: normalised − raw']['diff'], 0.476), 'Loss threshold vs PR indicator, Brazil (dAUC)': (B['baseline_pairs']['R_to_B: loss − PR']['diff'], 0.077),
    'Severity AUC (full vs partial)': (X['severity']['auc'], 0.991), 'SC windows flagged (XGBoost normalised)': (F['flag_rate'][f'xgb | {NRM}']['Short_circuit'], 1.0),
    'Calibration: rule FPR at La Réunion, 100 hours': (C['B_to_R']['random']['100']['rule_fpr']['mean'], 0.011),
}
bad = [(k, a, b) for k, (a, b) in expected.items() if abs(a - b) > 1e-3]
for k, (a, b) in expected.items(): print(f'{"OK  " if abs(a - b) <= 1e-3 else "FAIL"} {k}: {a:.4f} (expected {b})')
sys.exit(1 if bad else 0)
