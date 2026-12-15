"""Shared data loading, site-specific healthy reference (normalisation), models and evaluation helpers (revised protocol).

Changes with respect to the first submission (see docs/REVISION_NOTES.md):
  * The Brazilian healthy windows used to fit the reference (calibration set = healthy windows of the first 70 % of cycles)
    are NEVER used as test samples: every Brazilian test set is the last 30 % of the cycles of each file.
  * The Réunion reference is refitted inside every leave-fault-day-out fold, on healthy hours that exclude the held-out day and its neighbours.
  * The reference is fitted WITH an intercept (this is what the first submission implemented); Eqs. (1)-(3) of the manuscript now state it.
    fit_ref(..., intercept=False) reproduces the strictly homogeneous form as a sensitivity check.
  * Bootstrap: B = 2000 resamples; the same resamples are shared by all configurations evaluated on one test set (paired comparisons).
"""
import os, json, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import xgboost as xgb
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..')); DATA = os.path.join(ROOT, 'data', 'derived'); RES = os.path.join(ROOT, 'results'); FIG = os.path.join(ROOT, 'figures')
os.makedirs(RES, exist_ok=True); os.makedirs(FIG, exist_ok=True); os.makedirs(os.path.join(RES, 'tables'), exist_ok=True)
SEED = 42; GMIN = 300.0; B = 2000; BLOCK_CYCLES = 5; BLOCK_DAYS = 3; TRAIN_FRAC = 0.7; EQUIV_MARGIN = 0.03
rng = np.random.default_rng(SEED)
# ------------------------------------------------------------------ Brazil (all five classes; G >= 300)
W0 = pd.read_csv(os.path.join(DATA, 'ppgen_windows.csv')); W0['cond'] = W0.condition.str.replace('_csv', '')
W0['cls'] = W0.cond.str.extract(r'^\d+_(\w+?)(?:_Panel|$)')[0]; W0['panel'] = W0.cond.str.extract(r'Panel(\d)')[0].astype(float)
W0 = W0[(W0.G_mean > 5) & (W0.T_mean > 5)].rename(columns={'G_mean': 'G', 'T_mean': 'Ta', 'V_mean': 'V', 'I_mean': 'I', 'P_mean': 'P'}).copy()
_ncyc = W0.groupby('cond').cycle.transform('max') + 1; W0['split'] = np.where(W0.cycle < TRAIN_FRAC * _ncyc, 'train', 'test')
W0['y'] = W0.cls.isin(['Full_Shading', 'Partial_shading']).astype(int); W0['blk'] = W0.cycle // BLOCK_CYCLES
WB_ALL = W0[W0.G >= GMIN].copy()                                                   # five classes
W = WB_ALL[WB_ALL.cls.isin(['Standard', 'Full_Shading', 'Partial_shading'])].copy()   # three classes used for detection
# ------------------------------------------------------------------ Réunion (hourly, line 1 = shaded line)
D = pd.read_csv(os.path.join(DATA, 'reunion_hourly_qc.csv'), parse_dates=['date']); D = D.set_index(pd.to_datetime(D.hour_utc, utc=True)).sort_index()
R = D[D.qc & (D.G >= GMIN)].copy().rename(columns={'V1': 'V', 'I1': 'I', 'P1': 'P'}); R['y'] = R.is_fault.astype(int); R['blk'] = (R.date - pd.Timestamp('2021-01-01')).dt.days // BLOCK_DAYS   # non-overlapping blocks of 3 calendar days
# ------------------------------------------------------------------ site-specific healthy baseline (identical functional forms; WITH intercept as implemented)
def Xp(d): return np.c_[d.G, d.G * d.Ta, d.G ** 2]
def Xv(d): return np.c_[np.log(d.G), d.Ta, np.log(d.G) ** 2]
def fit_ref(h, intercept=True): return {k: LinearRegression(fit_intercept=intercept).fit(f(h), h[k]) for k, f in (('P', Xp), ('I', Xp), ('V', Xv))}
def add_norm(d, ref):
    d = d.copy(); d['P_ref'] = ref['P'].predict(Xp(d)); d['V_ref'] = ref['V'].predict(Xv(d)); d['I_ref'] = ref['I'].predict(Xp(d))
    d['loss'] = 1 - d.P / d.P_ref; d['Vrel'] = d.V / d.V_ref; d['Irel'] = d.I / d.I_ref; return d
# calibration sets (healthy only) -- strictly disjoint from every test set
CAL_B = W[(W.cls == 'Standard') & (W.split == 'train')]                           # 672 windows, 112 cycles
CAL_R = R[(R.y == 0) & (R.split.isin(['train', 'val']))]                          # 2,016 hours
refB = fit_ref(CAL_B); refR = fit_ref(CAL_R)
WN = add_norm(W, refB); RN = add_norm(R, refR); WBN = add_norm(WB_ALL, refB)
TRAIN_B, TEST_B = WN[WN.split == 'train'], WN[WN.split == 'test']                    # TEST_B never contains a calibration window
TRAIN_R = RN[RN.split != 'test']; TEST_R = RN[(RN.y == 1) | (RN.split == 'test')]  # positives (2022, not used for calibration) + healthy Jan-Apr 2023
assert not set(CAL_B.index) & set(TEST_B.index) if CAL_B.index.is_unique else True
FS = {'raw (G,T,V,I,P)': ['G', 'Ta', 'V', 'I', 'P'], 'physics-normalised (loss,Vrel,Irel)': ['loss', 'Vrel', 'Irel'], 'loss only': ['loss'], 'normalised + G,T': ['loss', 'Vrel', 'Irel', 'G', 'Ta']}
FS_SHORT = {'raw': 'raw (G,T,V,I,P)', 'norm': 'physics-normalised (loss,Vrel,Irel)', 'loss': 'loss only', 'normGT': 'normalised + G,T'}
def mk(name):
    if name == 'logreg': return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight='balanced'))
    if name == 'mlp': return make_pipeline(StandardScaler(), MLPClassifier((32, 32), max_iter=600, early_stopping=True, random_state=42))
    return xgb.XGBClassifier(n_estimators=250, max_depth=3, learning_rate=0.08, subsample=0.8, colsample_bytree=0.9, random_state=42, n_jobs=1)
def fit_model(name, cols, tr):
    m = mk(name)
    if name == 'xgb': m.fit(tr[cols], tr.y, sample_weight=np.where(tr.y == 1, (tr.y == 0).sum() / max(tr.y.sum(), 1), 1.0))
    else: m.fit(tr[cols], tr.y)
    return m
def predict(m, cols, te): return m.predict_proba(te[cols])[:, 1]
def fitpred(name, cols, tr, te): return predict(fit_model(name, cols, tr), cols, te)
# ------------------------------------------------------------------ metrics
def auc_fast(y, s):
    n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0: return np.nan
    return (rankdata(s)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
def ap_fast(y, s):
    if y.sum() == 0: return np.nan
    o = np.argsort(-s, kind='mergesort'); yy = y[o]; tp = np.cumsum(yy); return float((tp / np.arange(1, len(yy) + 1) * yy).sum() / yy.sum())
def thr_metrics(y, pred):
    y = np.asarray(y).astype(int); pred = np.asarray(pred).astype(int); tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else float('nan'); rec = tp / (tp + fn) if tp + fn else float('nan'); fpr = fp / (fp + tn) if fp + tn else float('nan'); tnr = 1 - fpr
    f1 = 2 * prec * rec / (prec + rec) if prec == prec and rec == rec and prec + rec > 0 else float('nan')
    return dict(precision=prec, recall=rec, f1=f1, fpr=fpr, bal=float((rec + tnr) / 2), tp=tp, fp=fp, fn=fn, tn=tn)
def metrics(y, s, thr=0.5):
    y = np.asarray(y).astype(int); s = np.asarray(s, float); return dict(auc=float(auc_fast(y, s)), ap=float(ap_fast(y, s)), prev=float(y.mean()), **thr_metrics(y, s > thr))
class Boot:
    """Block bootstrap whose resamples are drawn once and shared by every configuration evaluated on the same test set."""
    def __init__(self, ids, y, n=B, seed=SEED):
        r = np.random.default_rng(seed); ids = np.asarray(ids); self.y = np.asarray(y).astype(int); u = np.unique(ids); idx = {k: np.where(ids == k)[0] for k in u}; self.n_blocks = len(u); self.idx = []
        while len(self.idx) < n:
            ii = np.concatenate([idx[k] for k in r.choice(u, len(u))])
            if self.y[ii].min() != self.y[ii].max(): self.idx.append(ii)
    def dist(self, s, fn=auc_fast): s = np.asarray(s, float); return np.array([fn(self.y[ii], s[ii]) for ii in self.idx])
    def ci(self, s, fn=auc_fast): d = self.dist(s, fn); return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
    def paired(self, sa, sb, fn=auc_fast):
        sa = np.asarray(sa, float); sb = np.asarray(sb, float); d = np.array([fn(self.y[ii], sa[ii]) - fn(self.y[ii], sb[ii]) for ii in self.idx]); obs = fn(self.y, sa) - fn(self.y, sb)
        p = min(1.0, 2 * min(np.mean(d >= 0), np.mean(d <= 0))); lo, hi = np.percentile(d, [2.5, 97.5]); lo90, hi90 = np.percentile(d, [5, 95])
        return dict(diff=float(obs), ci=[float(lo), float(hi)], ci90=[float(lo90), float(hi90)], p=float(max(p, 1 / len(d))), equivalent=bool(lo90 > -EQUIV_MARGIN and hi90 < EQUIV_MARGIN))
def holm(ps):
    ps = np.asarray(ps, float); m = len(ps); order = np.argsort(ps); out = np.empty(m); run = 0.0
    for rank, i in enumerate(order): run = max(run, min(1.0, ps[i] * (m - rank))); out[i] = run
    return out
def jdump(obj, path): json.dump(obj, open(path, 'w'), indent=1, default=float)
if __name__ == '__main__':
    print('Brazil G>=300 windows (3 classes):', len(WN), '| train', len(TRAIN_B), '| test', len(TEST_B), '| test healthy', int((TEST_B.y == 0).sum()), '| calibration', len(CAL_B), 'windows,', CAL_B.cycle.nunique(), 'cycles')
    print('Réunion hours G>=300:', len(RN), '| positives', int(RN.y.sum()), '| calibration', len(CAL_R), '| test (pos + 2023 healthy)', len(TEST_R), '| healthy test', int((TEST_R.y == 0).sum()))
    print('overlap calibration/test Brazil:', len(set(map(tuple, CAL_B[['cond', 'cycle', 'segment']].values)) & set(map(tuple, TEST_B[['cond', 'cycle', 'segment']].values))))
