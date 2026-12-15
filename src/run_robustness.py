"""Reviewer 2, point 6: robustness to irradiance and temperature measurement errors, in all three settings (within Brazil, Brazil -> Réunion, Réunion -> Brazil).
Error models (applied to the TEST data only, after the reference was calibrated on clean data; detectors are not retrained):
  irradiance G : multiplicative random error  G' = G (1 + eps), eps ~ N(0, s^2), s = 1, 2, 5, 10, 20 %   (pyranometer relative uncertainty; ISO 9060 classes)
                 systematic gain bias        G' = G (1 + b), b = -10, -5, -2, +2, +5, +10 %              (calibration drift after commissioning)
                 missing irradiance replaced by the median of the target calibration set, q = 5, 10, 20 %
  temperature  : ADDITIVE random error       Ta' = Ta + eps, eps ~ N(0, s^2), s = 0.5, 1, 2, 5 degC      (temperature in degC is an interval scale: no multiplicative error)
                 systematic offset           Ta' = Ta + b, b = -5, -2, -1, +1, +2, +5 degC
  random errors: one draw per sensor reading (per hour at Réunion; per acquisition cycle and file in Brazil), 30 independent realisations per level.
  extra scenario 'bias in calibration and test': the same gain bias is present when the reference is fitted (it is then largely absorbed)."""
from common import *
N, Rw, L, G = FS_SHORT['norm'], FS_SHORT['raw'], FS_SHORT['loss'], FS_SHORT['normGT']; NREP = 30; out = {}; r = np.random.default_rng(SEED)
CFG = {'XGBoost raw': ('xgb', FS[Rw]), 'XGBoost normalised': ('xgb', FS[N]), 'XGBoost normalised + G,T': ('xgb', FS[G]), 'Logistic loss only': ('logreg', FS[L])}
SET = {'within_B': (TRAIN_B, TEST_B, refB, CAL_B), 'B_to_R': (WN, TEST_R, refR, CAL_R), 'R_to_B': (TRAIN_R, TEST_B, refB, CAL_B)}
def groups(te):  # sensor-reading identifiers: one reading per (file, cycle) in Brazil, per hour in Réunion
    return pd.factorize(te.cond.astype(str) + '_' + te.cycle.astype(str))[0] if 'cycle' in te.columns and te.cycle.notna().any() else np.arange(len(te))
def perturb(te, kind, lvl, gid, medG):
    t = te.copy(); n = gid.max() + 1
    if kind == 'G_noise': t['G'] = t.G * (1 + r.normal(0, lvl, n)[gid])
    elif kind == 'G_bias': t['G'] = t.G * (1 + lvl)
    elif kind == 'G_missing': t.loc[(r.random(n) < lvl)[gid], 'G'] = medG
    elif kind == 'T_noise': t['Ta'] = t.Ta + r.normal(0, lvl, n)[gid]
    elif kind == 'T_bias': t['Ta'] = t.Ta + lvl
    t['G'] = t.G.clip(lower=1); return t
SCEN = {'G_noise': [0.01, 0.02, 0.05, 0.10, 0.20], 'G_bias': [-0.10, -0.05, -0.02, 0.02, 0.05, 0.10], 'G_missing': [0.05, 0.10, 0.20], 'T_noise': [0.5, 1, 2, 5], 'T_bias': [-5, -2, -1, 1, 2, 5]}
for st, (src, te, ref, cal) in SET.items():
    mods = {k: (fit_model(m, c, src), c) for k, (m, c) in CFG.items()}; gid = groups(te); y = te.y.to_numpy(); medG = float(cal.G.median()); res = {}
    thr = float(np.percentile(add_norm(cal, ref).loss, 99))
    def evalrow(t):
        row = {k: float(auc_fast(y, predict(m, c, t))) for k, (m, c) in mods.items()}; mm = thr_metrics(y, t.loss.to_numpy() > thr); row['rule FPR'] = mm['fpr']; row['rule recall'] = mm['recall']; return row
    clean = add_norm(te, ref); res['clean'] = evalrow(clean); res['_thr'] = thr
    for kind, levels in SCEN.items():
        for lvl in levels:
            random = kind in ('G_noise', 'G_missing', 'T_noise'); reps = []
            for _ in range(NREP if random else 1):
                t = add_norm(perturb(te, kind, lvl, gid, medG), ref); reps.append(evalrow(t))
            df = pd.DataFrame(reps); res[f'{kind}|{lvl}'] = {k: dict(mean=float(df[k].mean()), sd=float(df[k].std(ddof=0)), lo=float(df[k].quantile(.025)), hi=float(df[k].quantile(.975))) for k in df.columns}
    for b in (-0.10, -0.05, 0.05, 0.10):   # bias present in calibration AND test
        calb = cal.copy(); calb['G'] = calb.G * (1 + b); refb = fit_ref(calb); t = te.copy(); t['G'] = t.G * (1 + b); t = add_norm(t, refb); thrb = float(np.percentile(add_norm(calb, refb).loss, 99)); row = {k: float(auc_fast(y, predict(m, c, t))) for k, (m, c) in mods.items()}; mm = thr_metrics(y, t.loss.to_numpy() > thrb); row['rule FPR'] = mm['fpr']; row['rule recall'] = mm['recall']; res[f'G_bias_cal_and_test|{b}'] = {k: dict(mean=v, sd=0.0, lo=v, hi=v) for k, v in row.items()}
    out[st] = res
jdump(out, os.path.join(RES, 'robustness_v2.json'))
for st, res in out.items():
    print('\n==', st, 'clean', {k: round(v, 3) for k, v in res['clean'].items()}, 'thr', round(res['_thr'], 3))
    for key, v in res.items():
        if key not in ('clean', '_thr'): print(f'  {key:28s}', ' | '.join(f'{k.replace("XGBoost", "X").replace("normalised", "n")[:14]:14s} {d["mean"]:.3f}' for k, d in v.items()))
