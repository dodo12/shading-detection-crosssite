"""Revised main experiments (A-D): within-site detection, cross-site transfer in both directions, with the corrected protocol.
Outputs results/main.json. Experiments are labelled as in the manuscript (Section 4.3)."""
import time
from common import *
MODELS = ('logreg', 'xgb', 'mlp'); out = {}
def pack(m, ci, ap_ci=None): return dict(m, auc_ci=ci, ap_ci=ap_ci)
def ev_all(y, S, boot, thr=0.5):
    res = {}
    for k, s in S.items(): m = metrics(y, s, thr); res[k] = pack(m, boot.ci(s), boot.ci(s, ap_fast))
    return res
# ---------------------------------------------------------------- A. within Brazil (reference: healthy train windows; test: last 30 % of cycles)
bT = Boot(TEST_B.blk, TEST_B.y); SB = {}; SC_B = {}      # SC_B: scores of within-Brazil models (reused below)
for mn in MODELS:
    for fn, cols in FS.items(): SB[f'{mn} | {fn}'] = fitpred(mn, cols, TRAIN_B, TEST_B)
out['A_within_brazil'] = ev_all(TEST_B.y.to_numpy(), SB, bT); out['A_n'] = dict(train=len(TRAIN_B), test=len(TEST_B), test_pos=int(TEST_B.y.sum()), test_neg=int((TEST_B.y == 0).sum()), blocks=bT.n_blocks)
# ---------------------------------------------------------------- B. within Réunion: leave-fault-day-out, reference REFITTED in every fold
def reunion_lfdo(Rd, intercept=True, models=MODELS, fsets=FS):
    """Rd: Réunion frame (raw columns, 'y', 'split', 'date'). Returns dict {(model, fs): Series of out-of-fold scores}, and the fault-day list."""
    fd = sorted(Rd.loc[Rd.y == 1, 'date'].unique()); S = {(m, f): pd.Series(np.nan, index=Rd.index) for m in models for f in fsets}
    nontest = Rd[Rd.split != 'test']
    for d_ in fd:
        ex = (nontest.date >= d_ - pd.Timedelta(days=1)) & (nontest.date <= d_ + pd.Timedelta(days=1)); tr_raw = nontest[~ex]; te_raw = Rd[Rd.date == d_]
        ref = fit_ref(tr_raw[tr_raw.y == 0], intercept); tr = add_norm(tr_raw, ref); te = add_norm(te_raw, ref)       # fold-specific reference
        for m in models:
            for f, cols in fsets.items(): S[(m, f)][te.index] = fitpred(m, cols, tr, te)
    ref = fit_ref(nontest[nontest.y == 0], intercept); tr = add_norm(nontest, ref); te = add_norm(Rd[Rd.split == 'test'], ref)   # test period 2023: reference and models from all non-test data
    for m in models:
        for f, cols in fsets.items(): S[(m, f)][te.index] = fitpred(m, cols, tr, te)
    return S, fd
t0 = time.time(); SR_raw, fd = reunion_lfdo(R); print('lfdo done', round(time.time() - t0), 's')
evmask = SR_raw[('xgb', FS_SHORT['norm'])].notna(); EVR = R[evmask]; bE = Boot(EVR.blk, EVR.y)
SR = {f'{m} | {f}': s[evmask].to_numpy() for (m, f), s in SR_raw.items()}
out['B_within_reunion'] = ev_all(EVR.y.to_numpy(), SR, bE); out['B_n'] = dict(n=len(EVR), pos=int(EVR.y.sum()), neg=int((EVR.y == 0).sum()), fault_days=len(fd), blocks=bE.n_blocks)
# ---------------------------------------------------------------- C. Brazil -> Réunion ; D. Réunion -> Brazil (independent calibration/test subsets)
bR = Boot(TEST_R.blk, TEST_R.y); SC = {}; SD = {}
for mn in MODELS:
    for fn, cols in FS.items():
        SC[f'{mn} | {fn}'] = fitpred(mn, cols, WN, TEST_R); SD[f'{mn} | {fn}'] = fitpred(mn, cols, TRAIN_R, TEST_B)
out['C_brazil_to_reunion'] = ev_all(TEST_R.y.to_numpy(), SC, bR); out['C_n'] = dict(test_pos=int(TEST_R.y.sum()), test_neg=int((TEST_R.y == 0).sum()), train=len(WN), blocks=bR.n_blocks)
out['D_reunion_to_brazil'] = ev_all(TEST_B.y.to_numpy(), SD, bT); out['D_n'] = dict(train=len(TRAIN_R), train_pos=int(TRAIN_R.y.sum()), test=len(TEST_B), test_pos=int(TEST_B.y.sum()), test_neg=int((TEST_B.y == 0).sum()))
# first-submission protocol (for the record): Réunion -> whole Brazil (calibration windows included in the test set)
WNall = WN; bOld = Boot(WNall.blk, WNall.y); old = {}
for mn in ('logreg', 'xgb'):
    for fn, cols in FS.items(): s = fitpred(mn, cols, TRAIN_R, WNall); old[f'{mn} | {fn}'] = dict(auc=float(auc_fast(WNall.y.to_numpy(), s)))
out['D_old_protocol_auc'] = old
# ---------------------------------------------------------------- paired comparisons (Holm over the six planned) and equivalence analysis
nf, rf, lo, gt = FS[FS_SHORT['norm']], FS[FS_SHORT['raw']], FS[FS_SHORT['loss']], FS[FS_SHORT['normGT']]; N, Rw, L, G = FS_SHORT['norm'], FS_SHORT['raw'], FS_SHORT['loss'], FS_SHORT['normGT']
six = {'XGBoost, Brazil → Réunion: normalised − raw': bR.paired(SC[f'xgb | {N}'], SC[f'xgb | {Rw}']),
       'XGBoost, Réunion → Brazil: normalised − raw': bT.paired(SD[f'xgb | {N}'], SD[f'xgb | {Rw}']),
       'XGBoost, Brazil → Réunion: loss only − normalised': bR.paired(SC[f'xgb | {L}'], SC[f'xgb | {N}']),
       'Logistic, Réunion → Brazil: loss only − normalised': bT.paired(SD[f'logreg | {L}'], SD[f'logreg | {N}']),
       'Within Brazil: XGBoost normalised − logistic raw': bT.paired(SB[f'xgb | {N}'], SB[f'logreg | {Rw}']),
       'Within Brazil: XGBoost normalised + G,T − XGBoost raw': bT.paired(SB[f'xgb | {G}'], SB[f'xgb | {Rw}'])}
ph = holm([v['p'] for v in six.values()]); 
for v, h in zip(six.values(), ph): v['p_holm'] = float(h)
out['paired_holm'] = six
eq = {}
for site, S_, b_ in (('Brazil', SB, bT), ('Réunion', SR, bE)):
    for fk in ('raw', 'norm', 'normGT', 'loss'):
        f = FS_SHORT[fk]
        for a, b in (('logreg', 'xgb'), ('mlp', 'xgb'), ('logreg', 'mlp')): eq[f'{site} | {fk} | {a} − {b}'] = b_.paired(S_[f'{a} | {f}'], S_[f'{b} | {f}'])
out['equivalence'] = eq
# domain gap on identical test samples (paired): within-site score of the same samples vs cross-site score
sub = R.index.get_indexer(TEST_R.index); gapR = {}; gapB = {}
for mn in MODELS:
    sw = SR_raw[(mn, N)].loc[TEST_R.index].to_numpy(); gapR[mn] = bR.paired(sw, SC[f'{mn} | {N}'])          # within-Réunion minus Brazil->Réunion
    gapB[mn] = bT.paired(SB[f'{mn} | {N}'], SD[f'{mn} | {N}'])                                                   # within-Brazil minus Réunion->Brazil
out['domain_gap'] = dict(reunion_target=gapR, brazil_target=gapB)
# within-Réunion AUC on the same samples as the cross-site test (positives + 2023 healthy hours)
out['B_within_reunion_on_TESTR'] = {f'{m} | {f}': float(auc_fast(TEST_R.y.to_numpy(), SR_raw[(m, f)].loc[TEST_R.index].to_numpy())) for (m, f) in SR_raw}
# ---------------------------------------------------------------- SHAP (within Brazil, XGBoost normalised + G,T)
m = fit_model('xgb', gt, TRAIN_B); contrib = m.get_booster().predict(xgb.DMatrix(TEST_B[gt]), pred_contribs=True)[:, :-1]; out['F_mean_abs_shap_brazil'] = dict(zip(gt, np.abs(contrib).mean(0).astype(float)))
# ---------------------------------------------------------------- model cost
cost = {}
for mn in MODELS:
    t = time.time(); mod = fit_model(mn, gt, TRAIN_B); tt = time.time() - t; t = time.time(); predict(mod, gt, TEST_B); ti = (time.time() - t) / len(TEST_B) * 1e6
    npar = len(gt) + 1 if mn == 'logreg' else (int(sum(c.size for c in mod[-1].coefs_) + sum(b.size for b in mod[-1].intercepts_)) if mn == 'mlp' else int(mod.get_booster().trees_to_dataframe().shape[0]))
    cost[mn] = dict(params_or_nodes=npar, train_s=float(tt), infer_us_per_sample=float(ti))
out['cost'] = cost
# ---------------------------------------------------------------- reference accuracy on independent healthy samples (in-sample for contrast)
def ref_err(ref, d):
    r = {}
    for k, f in (('P', Xp), ('I', Xp), ('V', Xv)):
        y = d[k].to_numpy(); p = ref[k].predict(f(d)); res = y - p; ss = ((y - y.mean()) ** 2).sum()
        r[k] = dict(r2=float(1 - (res ** 2).sum() / ss), rmse=float(np.sqrt((res ** 2).mean())), mae=float(np.abs(res).mean()), mape=float(np.mean(np.abs(res) / np.abs(y)) * 100), medape=float(np.median(np.abs(res) / np.abs(y)) * 100), bias_pct=float(np.mean(res / y) * 100))
    dn = add_norm(d, ref); q = dn.loss.to_numpy(); r['loss'] = dict(mean=float(q.mean()), sd=float(q.std(ddof=1)), q01=float(np.percentile(q, 1)), q99=float(np.percentile(q, 99)), mean_abs=float(np.abs(q).mean())); r['n'] = int(len(d)); return r
hB = TEST_B[TEST_B.y == 0]; hR = TEST_R[TEST_R.y == 0]
out['ref_errors'] = {'Brazil_independent': ref_err(refB, hB), 'Brazil_calibration': ref_err(refB, CAL_B), 'Reunion_independent': ref_err(refR, hR), 'Reunion_calibration': ref_err(refR, CAL_R)}
out['ref_coefs'] = {site: {k: dict(intercept=float(m_.intercept_), coef=[float(c) for c in m_.coef_]) for k, m_ in ref.items()} for site, ref in (('Brazil', refB), ('Reunion', refR))}
# ---------------------------------------------------------------- sensitivity: reference WITHOUT intercept (strictly homogeneous Eqs. 1-3 of the first submission)
def alt_reference(intercept):
    rb, rr = fit_ref(CAL_B, intercept), fit_ref(CAL_R, intercept); wn, rn = add_norm(W, rb), add_norm(R, rr); trb, teb = wn[wn.split == 'train'], wn[wn.split == 'test']; trr = rn[rn.split != 'test']; ter = rn[(rn.y == 1) | (rn.split == 'test')]; res = {}
    S_w, fd_ = reunion_lfdo(R, intercept, models=('logreg', 'xgb'), fsets={N: nf, L: lo}); mm = pd.Series(S_w[('xgb', N)]).notna(); ev = R[mm]
    for mn in ('logreg', 'xgb'):
        for fn in (N, L, Rw):
            cols = FS[fn]; res[f'{mn} | {fn}'] = dict(B_to_R=float(auc_fast(ter.y.to_numpy(), fitpred(mn, cols, wn, ter))), R_to_B=float(auc_fast(teb.y.to_numpy(), fitpred(mn, cols, trr, teb))), within_B=float(auc_fast(teb.y.to_numpy(), fitpred(mn, cols, trb, teb))),
                                                      within_R=float(auc_fast(ev.y.to_numpy(), S_w[(mn, fn)][mm].to_numpy())) if fn != Rw else None)
    return res
out['no_intercept_sensitivity'] = alt_reference(False); out['with_intercept_check'] = alt_reference(True)
# ---------------------------------------------------------------- label-criterion sensitivity (Réunion): positive = share of labelled records >= 0.5 (primary) or >= 0.9 (strict, hours 0.5-0.9 removed)
Rs = R[~((R.fault > 0.5) & (R.fault < 0.9))].copy(); Rs['y'] = (Rs.fault >= 0.9).astype(int); Rs['blk'] = (Rs.date - pd.Timestamp('2021-01-01')).dt.days // BLOCK_DAYS
ref_s = fit_ref(Rs[(Rs.y == 0) & Rs.split.isin(['train', 'val'])]); Rsn = add_norm(Rs, ref_s); trs = Rsn[Rsn.split != 'test']; tes = Rsn[(Rsn.y == 1) | (Rsn.split == 'test')]; bS = Boot(tes.blk, tes.y)
lab = dict(n_pos_primary=int(R.y.sum()), n_pos_strict=int(Rs.y.sum()), n_removed=int(len(R) - len(Rs)))
for mn, fn in (('xgb', N), ('logreg', L), ('xgb', L)): s = fitpred(mn, FS[fn], WN, tes); lab[f'B_to_R {mn} | {fn}'] = dict(auc=float(auc_fast(tes.y.to_numpy(), s)), ci=bS.ci(s))
S_s, _ = reunion_lfdo(Rs, models=('logreg', 'xgb'), fsets={N: nf, L: lo}); mm = S_s[('xgb', N)].notna(); evs = Rs[mm]
for mn, fn in (('xgb', N), ('logreg', L)): lab[f'within_R {mn} | {fn}'] = float(auc_fast(evs.y.to_numpy(), S_s[(mn, fn)][mm].to_numpy()))
out['label_sensitivity'] = lab
# per-type recall of the shading hours at threshold 0.5 (Brazil -> Réunion)
typ = TEST_R.assign(g=TEST_R.fault_code.map(lambda c: '2.x' if c == 2 else ('3.x' if c == 3 else ('4' if c == 4 else 'healthy'))) if True else None)
typ['g'] = np.where(TEST_R.y == 1, TEST_R.fault_code.map(lambda c: {2: '2.x', 3: '3.x', 4: '4'}.get(int(c), '?')), 'healthy')
tr_ = {}
for mn, fn in (('xgb', N), ('logreg', L), ('logreg', N)):
    s = SC[f'{mn} | {fn}']; tr_[f'{mn} | {fn}'] = {g: dict(n=int((typ.g == g).sum()), detected=float((s[(typ.g == g).to_numpy()] > 0.5).mean())) for g in ('2.x', '3.x', '4', 'healthy')}
out['reunion_recall_by_type_B_to_R'] = tr_
jdump(out, os.path.join(RES, 'main.json'))
def show(t, d):
    print('\n' + t)
    for k, v in d.items(): print(f'  {k:50s} AUC {v["auc"]:.3f} [{v["auc_ci"][0]:.3f},{v["auc_ci"][1]:.3f}] AP {v["ap"]:.3f} (prev {v["prev"]:.2f}) P {v["precision"]:.3f} R {v["recall"]:.3f} F1 {v["f1"]:.3f} FPR {v["fpr"]:.3f} BA {v["bal"]:.3f}')
show('A within Brazil ' + str(out['A_n']), out['A_within_brazil']); show('B within Réunion ' + str(out['B_n']), out['B_within_reunion']); show('C B->R ' + str(out['C_n']), out['C_brazil_to_reunion']); show('D R->B ' + str(out['D_n']), out['D_reunion_to_brazil'])
print('\nOld protocol D AUC', {k: round(v['auc'], 3) for k, v in old.items()})
print('\nSix:'); [print(' ', k, {a: (np.round(b, 3).tolist() if isinstance(b, (list, float)) else b) for a, b in v.items()}) for k, v in six.items()]
print('\nEquivalence:'); [print(' ', k, round(v['diff'], 3), np.round(v['ci90'], 3).tolist(), v['equivalent']) for k, v in eq.items()]
print('\nGap', {s: {m: (round(v['diff'], 3), np.round(v['ci'], 3).tolist()) for m, v in d.items()} for s, d in out['domain_gap'].items()})
print('\nRef errors', json.dumps(out['ref_errors'], indent=0)[:3000]); print('\nSHAP', out['F_mean_abs_shap_brazil']); print('cost', cost); print('\nNo intercept', json.dumps(out['no_intercept_sensitivity'], indent=0)[:1800]); print('\nLabel sens', lab); print('\nRecall by type', tr_)
print('Within Réunion on TEST_R', {k: round(v, 3) for k, v in out['B_within_reunion_on_TESTR'].items() if 'xgb' in k or 'logreg' in k})
