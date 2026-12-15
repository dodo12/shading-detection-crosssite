"""Reviewer 2, points 1 and 4: conventional performance-ratio indicator and simple relative-loss thresholding versus the learned detectors,
with precision, recall, F1, PR-AUC and false-positive rate. Also the justification of the bootstrap block size (point 5)."""
from common import *
from scipy.stats import rankdata
M = json.load(open(os.path.join(RES, 'main.json'))); out = {}
N, Rw, L, G = FS_SHORT['norm'], FS_SHORT['raw'], FS_SHORT['loss'], FS_SHORT['normGT']
def pr_score(d, cal):  # conventional performance-ratio indicator, calibrated on the healthy data of the site (no rated power needed): PR = (P/G) / median_healthy(P/G); score = 1 - PR
    return 1 - (d.P / d.G) / (cal.P / cal.G).median()
def youden_thr(y, s):
    o = np.argsort(s); ss = np.sort(np.unique(s)); best, bt = -1, ss[0]
    for t in np.quantile(ss, np.linspace(0.02, 0.98, 97)):
        m = thr_metrics(y, s > t); j = m['recall'] + (1 - m['fpr']) - 1
        if j > best: best, bt = j, t
    return float(bt)
def row(y, s, thr, b):
    m = thr_metrics(y, s > thr); return dict(auc=float(auc_fast(y, s)), auc_ci=b.ci(s), ap=float(ap_fast(y, s)), thr=float(thr), **{k: m[k] for k in ('precision', 'recall', 'f1', 'fpr', 'bal')})
settings = {}
# (name, test frame, target calibration frame, source frame used for the Youden threshold)
bT = Boot(TEST_B.blk, TEST_B.y); bR = Boot(TEST_R.blk, TEST_R.y)
cfg = {'B_to_R': (TEST_R, CAL_R, WN, bR), 'R_to_B': (TEST_B, CAL_B, TRAIN_R, bT), 'within_B': (TEST_B, CAL_B, TRAIN_B, bT), 'within_R': (TEST_R, CAL_R, None, bR)}
res = {}
for k, (te, cal, src, b) in cfg.items():
    y = te.y.to_numpy(); calN = add_norm(cal, refB if k in ('R_to_B', 'within_B') else refR); r = {}
    sl = te.loss.to_numpy(); sc = calN.loss.to_numpy(); spr = pr_score(te, cal).to_numpy(); cpr = pr_score(cal, cal).to_numpy()
    r['PR indicator (healthy-quantile threshold)'] = row(y, spr, np.percentile(cpr, 99), b)
    r['Relative loss, fixed 5 %'] = row(y, sl, 0.05, b); r['Relative loss, fixed 10 %'] = row(y, sl, 0.10, b)
    r['Relative loss, healthy 99th percentile'] = row(y, sl, np.percentile(sc, 99), b)
    if src is not None: r['Relative loss, Youden threshold from source'] = row(y, sl, youden_thr(src.y.to_numpy(), src.loss.to_numpy()), b)
    sd_ = {'B_to_R': M['C_brazil_to_reunion'], 'R_to_B': M['D_reunion_to_brazil'], 'within_B': M['A_within_brazil'], 'within_R': M['B_within_reunion']}[k]
    for name, key in (('Logistic, relative loss only', f'logreg | {L}'), ('Logistic, normalised (ℓ, Vrel, Irel)', f'logreg | {N}'), ('XGBoost, normalised', f'xgb | {N}'), ('MLP, normalised', f'mlp | {N}'), ('XGBoost, raw', f'xgb | {Rw}')):
        v = sd_[key]; r[name] = dict(auc=v['auc'], auc_ci=v['auc_ci'], ap=v['ap'], thr=0.5, precision=v['precision'], recall=v['recall'], f1=v['f1'], fpr=v['fpr'], bal=v['bal'])
    r['_prev'] = float(y.mean()); r['_healthy_q99_cal'] = float(np.percentile(sc, 99)); res[k] = r
out['baselines'] = res
# paired AUC: PR indicator vs relative loss, and relative loss vs XGBoost normalised (same resamples)
pair = {}
for k, (te, cal, src, b) in cfg.items():
    spr = pr_score(te, cal).to_numpy(); sl = te.loss.to_numpy(); sx = {'B_to_R': None}.get(k)
    pair[f'{k}: loss − PR'] = b.paired(sl, spr)
pair['B_to_R: loss − XGBoost normalised'] = bR.paired(TEST_R.loss.to_numpy(), fitpred('xgb', FS[N], WN, TEST_R)); pair['R_to_B: loss − XGBoost normalised'] = bT.paired(TEST_B.loss.to_numpy(), fitpred('xgb', FS[N], TRAIN_R, TEST_B))
pair['within_B: loss − XGBoost normalised'] = bT.paired(TEST_B.loss.to_numpy(), fitpred('xgb', FS[N], TRAIN_B, TEST_B))
out['baseline_pairs'] = pair
# ---------------------------------------------------------------- block-size justification
def acf(x, l): x = np.asarray(x, float); x = x - x.mean(); return float((x[:-l] * x[l:]).sum() / (x * x).sum())
std = W0[(W0.cond == '00_Standard')].sort_values('cycle').groupby('cycle').agg(G=('G', 'first'), Ta=('Ta', 'first')); sdn = WBN[(WBN.cond == '00_Standard')].groupby('cycle').loss.mean()
a = {'G_cycle_acf': {l: acf(std.G.values, l) for l in (1, 2, 3, 4, 5, 6, 8, 10)}, 'loss_cycle_acf_standard': {l: acf(sdn.values, l) for l in (1, 2, 3, 4, 5, 6)}}
Gc = W0.groupby(['cond', 'cycle']).G.first().unstack(0); c = Gc.corr().values; a['G_crosscond_mean_r'] = float((c.sum() - len(c)) / (len(c) ** 2 - len(c))); a['G_crosscond_min_r'] = float(c[~np.eye(len(c), dtype=bool)].min())
# Réunion: hourly autocorrelation of the relative loss within healthy days, and day-to-day autocorrelation of the daily mean
hh = RN[RN.y == 0].sort_index(); dm = hh.groupby('date').loss.mean(); a['reunion_loss_daily_mean_acf'] = {l: acf(dm.values, l) for l in (1, 2, 3, 7)}
hh2 = hh.assign(prev=hh.loss.shift(1), same=lambda d: d.date == d.date.shift(1), consec=lambda d: (d.index.to_series().diff() == pd.Timedelta(hours=1)).values)
q = hh2[hh2.same & hh2.consec].dropna(subset=['prev']); a['reunion_loss_hourly_lag1_r'] = float(np.corrcoef(q.loss, q.prev)[0, 1])
cs = {}
def width(b, s): ci = b.ci(s); return dict(lo=ci[0], hi=ci[1], width=ci[1] - ci[0], blocks=b.n_blocks)
s_wb = fitpred('xgb', FS[N], TRAIN_B, TEST_B); s_rb = fitpred('xgb', FS[N], TRAIN_R, TEST_B); s_br = fitpred('xgb', FS[N], WN, TEST_R)
for nb in (1, 2, 5, 10, 20): cs[f'Brazil within, block={nb} cycles'] = width(Boot(TEST_B.cycle // nb, TEST_B.y, n=1000), s_wb); cs[f'Brazil R->B, block={nb} cycles'] = width(Boot(TEST_B.cycle // nb, TEST_B.y, n=1000), s_rb)
cs['Brazil within, iid windows'] = width(Boot(np.arange(len(TEST_B)), TEST_B.y, n=1000), s_wb); cs['Brazil R->B, iid windows'] = width(Boot(np.arange(len(TEST_B)), TEST_B.y, n=1000), s_rb)
dd = (TEST_R.date - pd.Timestamp('2021-01-01')).dt.days.to_numpy()
for nb in (1, 2, 3, 7): cs[f'Réunion B->R, block={nb} day(s)'] = width(Boot(dd // nb, TEST_R.y, n=1000), s_br)
cs['Réunion B->R, iid hours'] = width(Boot(np.arange(len(TEST_R)), TEST_R.y, n=1000), s_br)
out['acf'] = a; out['block_size_ci_width'] = cs
jdump(out, os.path.join(RES, 'baselines.json'))
for k, r in res.items():
    print('\n' + k, 'prevalence', round(r['_prev'], 3), 'healthy q99 cal', round(r['_healthy_q99_cal'], 3))
    for n, v in r.items():
        if not n.startswith('_'): print(f'  {n:46s} AUC {v["auc"]:.3f} AP {v["ap"]:.3f} thr {v["thr"]:.3f} P {v["precision"]:.3f} R {v["recall"]:.3f} F1 {v["f1"]:.3f} FPR {v["fpr"]:.3f} BA {v["bal"]:.3f}')
print('\nPairs'); [print(' ', k, round(v['diff'], 4), np.round(v['ci'], 3).tolist(), round(v['p'], 4)) for k, v in pair.items()]
print('\nACF', json.dumps(a, indent=0)); print('\nCI width by block size'); [print(' ', k, {x: round(y, 3) for x, y in v.items()}) for k, v in cs.items()]
