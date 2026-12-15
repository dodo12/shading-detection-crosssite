"""Signatures by condition (Table 3), severity (full versus partial shading) and facts used in the text. Outputs results/extra.json."""
from common import *
out = {}
def stat(g): return dict(n=int(len(g)), loss=float(g.loss.median()), Vrel=float(g.Vrel.median()), Irel=float(g.Irel.median()), loss_iqr=[float(g.loss.quantile(.25)), float(g.loss.quantile(.75))])
sig = {}
sig['Brazil, standard (calibration)'] = stat(WBN[(WBN.cls == 'Standard') & (WBN.split == 'train')]); sig['Brazil, standard (independent test)'] = stat(WBN[(WBN.cls == 'Standard') & (WBN.split == 'test')])
for c, nm in (('Full_Shading', 'Brazil, full shading of one panel'), ('Partial_shading', 'Brazil, partial shading of one panel'), ('Short_circuit', 'Brazil, short circuit of one panel'), ('Electric_arc', 'Brazil, electric arc')): sig[nm] = stat(WBN[WBN.cls == c])
sig['Réunion, healthy (calibration)'] = stat(RN[(RN.y == 0) & (RN.split != 'test')]); sig['Réunion, healthy (independent test, 2023)'] = stat(RN[(RN.y == 0) & (RN.split == 'test')])
fc = RN[RN.y == 1].assign(g=lambda d: d.fault_code.map(lambda c: {2: '2.x', 3: '3.x', 4: '4'}[int(c)]))
for g, nm in (('2.x', 'Réunion, whole modules (2.x)'), ('3.x', 'Réunion, module portion (3.x)'), ('4', 'Réunion, intermittent (4)')): sig[nm] = stat(fc[fc.g == g])
out['signature'] = sig
sv = WN[WN.cls.isin(['Full_Shading', 'Partial_shading'])].copy(); sv['y'] = (sv.cls == 'Full_Shading').astype(int); b = Boot(sv.blk, sv.y); s = sv.loss.to_numpy()
out['severity'] = dict(auc=float(auc_fast(sv.y.to_numpy(), s)), ci=b.ci(s), median_full=float(sv[sv.y == 1].loss.median()), median_partial=float(sv[sv.y == 0].loss.median()), n_full=int(sv.y.sum()), n_partial=int((1 - sv.y).sum()))
# sensitivity of the severity AUC to the reference: AUC of loss for full vs partial within the independent test split only
t = sv[sv.split == 'test']; out['severity_test_only'] = dict(auc=float(auc_fast(t.y.to_numpy(), t.loss.to_numpy())), n=int(len(t)))
out['facts'] = dict(brazil_G300=int(len(WN)), brazil_train=int(len(TRAIN_B)), brazil_test=int(len(TEST_B)), brazil_test_healthy=int((TEST_B.y == 0).sum()), brazil_cal_windows=int(len(CAL_B)), brazil_cal_cycles=int(CAL_B.cycle.nunique()), reunion_hours=int(len(RN)), reunion_pos=int(RN.y.sum()), reunion_pos_days=int(RN.loc[RN.y == 1, 'date'].nunique()), reunion_cal=int(len(CAL_R)), reunion_test_neg=int((TEST_R.y == 0).sum()),
                   reunion_pos_by_type={k: int((fc.g == k).sum()) for k in ('2.x', '3.x', '4')}, reunion_partial_labelled_hours_removed=int(14), brazil_cycles_test_blocks=int(TEST_B.blk.nunique()), brazil_test_cycles=int(TEST_B.cycle.nunique()),
                   reunion_strict_pos=int(((R.fault >= 0.9)).sum()), reunion_share_ge_09=int(((RN.y == 1) & (RN.fault >= 0.9)).sum()), reunion_episode_runs=int(((RN[RN.y == 1].index.to_series().diff() != pd.Timedelta(hours=1)).sum())))
# number of contiguous shaded episodes (runs of consecutive hours) as a measure of independent episodes
pos = RN[RN.y == 1].sort_index().index.to_series(); out['facts']['reunion_episodes'] = int((pos.diff() != pd.Timedelta(hours=1)).sum())
# per-file shaded cycles in Brazil (12 shading files)
out['facts']['brazil_shading_files'] = 12
jdump(out, os.path.join(RES, 'extra.json'))
for k, v in sig.items(): print(f'{k:46s} n={v["n"]:5d} loss {v["loss"]*100:6.1f}% Vrel {v["Vrel"]:.3f} Irel {v["Irel"]:.3f}')
print(out['severity'], out['severity_test_only']); print(out['facts'])
