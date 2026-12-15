"""Reviewer 2, point 4: can the shading detectors distinguish shading from the short circuits and the electric arc of the Brazilian dataset?
(i) fraction of short-circuit/arc windows flagged as shading by detectors trained on shading-versus-healthy; (ii) AUC of shading versus other faults;
(iii) four-class classifier (healthy / shading / short circuit / arc). Chronological split (first 70 % of cycles train, last 30 % test), reference fitted on healthy training windows only."""
from common import *
N, Rw, L, G = FS_SHORT['norm'], FS_SHORT['raw'], FS_SHORT['loss'], FS_SHORT['normGT']; out = {}
WA = WBN.copy(); WA['fam'] = WA.cls.map({'Standard': 'healthy', 'Full_Shading': 'shading', 'Partial_shading': 'shading', 'Short_circuit': 'short circuit', 'Electric_arc': 'arc'})
trA, teA = WA[WA.split == 'train'], WA[WA.split == 'test']; out['n'] = {k: dict(train=int((trA.cls == k).sum()), test=int((teA.cls == k).sum())) for k in ('Standard', 'Full_Shading', 'Partial_shading', 'Short_circuit', 'Electric_arc')}
trB_, teB_ = trA[trA.cls.isin(['Standard', 'Full_Shading', 'Partial_shading'])], teA
# signature medians (all windows G >= 300), and 5-95 percentiles
out['signature'] = {k: dict(n=int(len(g)), loss=float(g.loss.median()), Vrel=float(g.Vrel.median()), Irel=float(g.Irel.median())) for k, g in WA.groupby('cls')}
# (i) shading detectors applied to the other faults of the TEST split
rows = {}; scores = {}
for mn, fn in (('logreg', L), ('logreg', N), ('xgb', N), ('mlp', N), ('xgb', Rw)):
    m = fit_model(mn, FS[fn], trB_); s = predict(m, FS[fn], teA); scores[f'{mn} | {fn}'] = s
    rows[f'{mn} | {fn}'] = {k: float((s[(teA.cls == k).to_numpy()] > 0.5).mean()) for k in ('Standard', 'Full_Shading', 'Partial_shading', 'Short_circuit', 'Electric_arc')}
thr = float(np.percentile(add_norm(CAL_B, refB).loss, 99)); sl = teA.loss.to_numpy(); rows['ℓ > healthy 99th percentile'] = {k: float((sl[(teA.cls == k).to_numpy()] > thr).mean()) for k in ('Standard', 'Full_Shading', 'Partial_shading', 'Short_circuit', 'Electric_arc')}
scores['ℓ'] = sl; out['flag_rate'] = rows
# (ii) AUC shading vs other faults (SC + arc) on the test split, block bootstrap by 5-cycle block
sub = teA[teA.fam.isin(['shading', 'short circuit', 'arc'])]; ys = (sub.fam == 'shading').astype(int).to_numpy(); bs = Boot(sub.blk, ys); auc2 = {}
for k, s in scores.items():
    ss = pd.Series(s, index=teA.index).loc[sub.index].to_numpy(); auc2[k] = dict(auc=float(auc_fast(ys, ss)), ci=bs.ci(ss))
out['auc_shading_vs_other_faults'] = auc2
# AUC of the relative voltage alone for partial shading vs short circuit (the two have similar losses)
ps = teA[teA.cls.isin(['Partial_shading', 'Short_circuit'])]; bp = Boot(ps.blk, (ps.cls == 'Partial_shading').astype(int)); yv = (ps.cls == 'Partial_shading').astype(int).to_numpy()
out['partial_vs_sc_Vrel'] = dict(auc=float(auc_fast(yv, ps.Vrel.to_numpy())), ci=bp.ci(ps.Vrel.to_numpy())); out['partial_vs_sc_loss'] = dict(auc=float(auc_fast(yv, ps.loss.to_numpy())), ci=bp.ci(ps.loss.to_numpy()))
# (iii) four-class classifier
classes = ['healthy', 'shading', 'short circuit', 'arc']; yc = pd.Categorical(trA.fam, categories=classes).codes; yt = pd.Categorical(teA.fam, categories=classes).codes; four = {}
def macro_recall(y, p):
    r_ = [np.mean(p[y == c] == c) for c in range(4) if (y == c).any()]; return float(np.mean(r_))
bt = np.random.default_rng(SEED); ids = teA.blk.to_numpy(); u = np.unique(ids); idx = {k: np.where(ids == k)[0] for k in u}
draws = [np.concatenate([idx[k] for k in bt.choice(u, len(u))]) for _ in range(1000)]
for mn in ('logreg', 'xgb'):
    for fn in (N, G, Rw):
        cols = FS[fn]
        if mn == 'logreg': mdl = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight='balanced'))
        else: mdl = xgb.XGBClassifier(n_estimators=250, max_depth=3, learning_rate=0.08, subsample=0.8, colsample_bytree=0.9, random_state=42, n_jobs=1, objective='multi:softprob')
        if mn == 'xgb':
            cw = pd.Series(yc).map(len(yc) / (4 * pd.Series(yc).value_counts())).to_numpy(); mdl.fit(trA[cols], yc, sample_weight=cw)
        else: mdl.fit(trA[cols], yc)
        p = mdl.predict(teA[cols]); cm = np.zeros((4, 4), int)
        for a, b_ in zip(yt, p): cm[a, b_] += 1
        bal = macro_recall(yt, p); bci = [float(np.percentile([macro_recall(yt[d], p[d]) for d in draws], q)) for q in (2.5, 97.5)]
        four[f'{mn} | {fn}'] = dict(bal_acc=bal, bal_ci=bci, recall={c: float(cm[i, i] / cm[i].sum()) for i, c in enumerate(classes)}, confusion=cm.tolist())
out['four_class'] = four; out['classes'] = classes
jdump(out, os.path.join(RES, 'fault_discrimination.json'))
print('n', out['n']); print('signature', {k: {a: round(b, 3) for a, b in v.items()} for k, v in out['signature'].items()})
print('\nflag rate (prob>0.5) on test windows'); [print(f'  {k:42s}', {a: round(b, 3) for a, b in v.items()}) for k, v in rows.items()]
print('\nAUC shading vs other faults'); [print(f'  {k:42s} {v["auc"]:.3f} {np.round(v["ci"], 3).tolist()}') for k, v in auc2.items()]
print('partial vs SC, Vrel', out['partial_vs_sc_Vrel'], 'loss', out['partial_vs_sc_loss'])
print('\nfour-class'); [print(f'  {k:42s} BA {v["bal_acc"]:.3f} {np.round(v["bal_ci"], 3).tolist()} recall', {a: round(b, 3) for a, b in v['recall'].items()}) for k, v in four.items()]
print(np.array(four[f'xgb | {N}']['confusion']))
