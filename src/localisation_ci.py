"""Reviewer 2, point 5: uncertainty estimates for the panel-localisation task.
Same data, features, models and chronological split as feasibility_localisation.py; added: (i) 95 % block-bootstrap intervals of the balanced accuracy
(5-cycle blocks, 2000 resamples) and (ii) a stratified permutation test of the null hypothesis that predictions carry no information on the shaded panel
(panel labels permuted within each (cycle, segment) stratum, i.e. among the six panel files recorded in the same acquisition cycle; 2000 permutations),
with Holm correction over the 20 tests."""
from common import *
from sklearn.metrics import balanced_accuracy_score
W1 = W0.copy(); W1['PG'] = W1.P / W1.G; W1['VG'] = W1.V / W1.G; W1['IG'] = W1.I / W1.G
FE = {'G,T only': ['G', 'Ta'], 'means (V,I,P)': ['V', 'I', 'P'], 'means + G,T': ['V', 'I', 'P', 'G', 'Ta', 'PG'], 'ripple only (std/min/max)': ['V_std', 'I_std', 'P_std', 'V_min', 'V_max', 'I_min', 'I_max'],
      'all window features': ['V', 'V_std', 'V_min', 'V_max', 'I', 'I_std', 'I_min', 'I_max', 'P', 'P_std', 'G', 'Ta', 'PG', 'VG', 'IG']}
rp = np.random.default_rng(SEED); out = {}; allp = []; keys = []
for cls, nm in (('Full_Shading', 'loc_full'), ('Partial_shading', 'loc_partial')):
    sub = W1[W1.cls == cls]; tr, te = sub[sub.split == 'train'], sub[sub.split == 'test']; ytr = tr.panel.astype(int).to_numpy() - 1; yte = te.panel.astype(int).to_numpy() - 1
    strata = pd.factorize(te.cycle.astype(str) + '_' + te.segment.astype(str))[0]; sidx = [np.where(strata == k)[0] for k in np.unique(strata)]
    ids = te.blk.to_numpy(); u = np.unique(ids); bidx = {k: np.where(ids == k)[0] for k in u}; draws = [np.concatenate([bidx[k] for k in rp.choice(u, len(u))]) for _ in range(B)]
    out[nm] = {}
    for fn, cols in FE.items():
        out[nm][fn] = {}
        for mn in ('logreg', 'xgb'):
            if mn == 'logreg': mdl = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
            else: mdl = xgb.XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=1)
            mdl.fit(tr[cols], ytr); p = mdl.predict(te[cols]); ba = balanced_accuracy_score(yte, p)
            bs = np.array([balanced_accuracy_score(yte[d], p[d]) for d in draws]); lo, hi = np.percentile(bs, [2.5, 97.5])
            null = np.empty(B)
            for b_ in range(B):
                yp = yte.copy()
                for ii in sidx: yp[ii] = yte[ii][rp.permutation(len(ii))]
                null[b_] = balanced_accuracy_score(yp, p)
            pv = (1 + (null >= ba).sum()) / (1 + B); out[nm][fn][mn] = dict(bal_acc=float(ba), ci=[float(lo), float(hi)], p_perm=float(pv), null_mean=float(null.mean()), null_sd=float(null.std()), null_q95=float(np.percentile(null, 95)))
            allp.append(pv); keys.append((nm, fn, mn))
ph = holm(allp)
for (nm, fn, mn), h in zip(keys, ph): out[nm][fn][mn]['p_holm'] = float(h)
jdump(out, os.path.join(RES, 'localisation_ci.json'))
for nm in out:
    print('\n' + nm)
    for fn, d in out[nm].items(): print(f'  {fn:28s}', ' | '.join(f'{mn}: BA {v["bal_acc"]:.3f} [{v["ci"][0]:.3f},{v["ci"][1]:.3f}] p={v["p_perm"]:.3f} pHolm={v["p_holm"]:.3f}' for mn, v in d.items()), '| null', round(d['xgb']['null_mean'], 3), '±', round(d['xgb']['null_sd'], 3))
