"""Reviewer 2, point 3: sensitivity of cross-site detection to the amount of healthy TARGET-site calibration data.
Source-site models are trained once (on the full source site); only the reference of the target site is refitted on random subsets of its healthy
calibration set (100 draws per size). The test sets are fixed and disjoint from the calibration pool.
Size unit: independent samples = healthy hours (Réunion) or acquisition cycles (Brazil; the six windows of a cycle share the same G and T)."""
from common import *
N, Rw, L = FS_SHORT['norm'], FS_SHORT['raw'], FS_SHORT['loss']; NDRAW = 100; out = {}
r = np.random.default_rng(SEED)
def models(src): return {f'{m} | {f}': (fit_model(m, FS[f], src), FS[f]) for m, f in (('xgb', N), ('xgb', L), ('logreg', L), ('logreg', N))}
def run(direction, test, pool, sizes, mdl, unit_ids, kind):
    y = test.y.to_numpy(); res = {}; ids = pool[unit_ids].to_numpy(); u = np.unique(ids)
    def evaluate(sub):
        ref = fit_ref(sub); t = add_norm(test, ref); row = {k: float(auc_fast(y, predict(m, c, t))) for k, (m, c) in mdl.items()}
        q99 = np.percentile(add_norm(sub, ref).loss, 99); sl = t.loss.to_numpy(); mm = thr_metrics(y, sl > q99); row.update({'rule_auc': float(auc_fast(y, sl)), 'rule_fpr': mm['fpr'], 'rule_recall': mm['recall'], 'rule_f1': mm['f1'], 'rule_thr': float(q99)}); return row
    for n in sizes:
        rows = []
        for _ in range(NDRAW if n < len(u) else 1):
            sel = r.choice(u, n, replace=False); rows.append(evaluate(pool[np.isin(ids, sel)]))
        df = pd.DataFrame(rows); res[n] = {c: dict(mean=float(df[c].mean()), lo=float(df[c].quantile(.025)), hi=float(df[c].quantile(.975)), sd=float(df[c].std(ddof=0))) for c in df.columns}
    # chronological variant: the first n units after commissioning
    chron = {}; order = pool.assign(_u=ids).sort_index() if kind == 'R' else pool.sort_values(['cycle']); first = list(dict.fromkeys(order[unit_ids].tolist()))
    for n in sizes:
        chron[n] = evaluate(pool[np.isin(ids, first[:n])])
    return dict(sizes=list(sizes), random=res, chronological=chron, n_units_full=int(len(u)), y_prev=float(y.mean()))
# Brazil -> Réunion: calibrate Réunion on subsets of its 2,016 healthy hours (unit = hour)
mB = models(WN); out['B_to_R'] = run('B_to_R', TEST_R, CAL_R.assign(unit=np.arange(len(CAL_R))), [10, 20, 50, 100, 250, 500, 1000, len(CAL_R)], mB, 'unit', 'R')
# Réunion -> Brazil: calibrate Brazil on subsets of its 112 healthy cycles (unit = cycle; 6 windows each)
mR = models(TRAIN_R); out['R_to_B'] = run('R_to_B', TEST_B, CAL_B.assign(unit=CAL_B.cycle), [5, 10, 20, 40, 80, CAL_B.cycle.nunique()], mR, 'unit', 'B')
jdump(out, os.path.join(RES, 'calibration_sensitivity.json'))
for d in ('B_to_R', 'R_to_B'):
    print('\n' + d, 'full units', out[d]['n_units_full'])
    for n in out[d]['sizes']:
        v = out[d]['random'][n]; c = out[d]['chronological'][n]
        print(f'  n={n:5d} xgb-norm {v["xgb | " + N]["mean"]:.3f} [{v["xgb | " + N]["lo"]:.3f},{v["xgb | " + N]["hi"]:.3f}] | xgb-loss {v["xgb | " + L]["mean"]:.3f} | logreg-loss {v["logreg | " + L]["mean"]:.3f} [{v["logreg | " + L]["lo"]:.3f},{v["logreg | " + L]["hi"]:.3f}] | rule AUC {v["rule_auc"]["mean"]:.3f} FPR {v["rule_fpr"]["mean"]:.3f} rec {v["rule_recall"]["mean"]:.3f} F1 {v["rule_f1"]["mean"]:.3f} thr {v["rule_thr"]["mean"]:.3f} || chron xgb-norm {c["xgb | " + N]:.3f} logreg-loss {c["logreg | " + L]:.3f} rule FPR {c["rule_fpr"]:.3f}')
