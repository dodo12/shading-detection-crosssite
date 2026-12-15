"""All figures of the revised manuscript (PNG 300 dpi + PDF) from the JSON results written by run_*.py."""
from common import *
from figstyle import *
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
J = lambda n: json.load(open(os.path.join(RES, n)))
M, CAL, ROB, LOC, EX, FLT = J('main.json'), J('calibration_sensitivity.json'), J('robustness_v2.json'), J('localisation_ci.json'), J('extra.json'), J('fault_discrimination.json')
N, Rw, L, G = FS_SHORT['norm'], FS_SHORT['raw'], FS_SHORT['loss'], FS_SHORT['normGT']
# ---------------- Fig 1 workflow
def box(ax, x, y, w, h, t, fc='#F2F2F2', fs=7, bold=False): ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.06', fc=fc, ec='#444', lw=0.8)); ax.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=fs, fontweight='bold' if bold else 'normal', linespacing=1.25)
def arr(ax, p, q): ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=8, lw=0.9, color='#444'))
fig, ax = plt.subplots(figsize=(W2, 3.6)); ax.set_xlim(0, 14.6); ax.set_ylim(0, 7.2); ax.axis('off')
box(ax, 0.1, 4.8, 3.4, 1.9, 'Brazil: PPGEN-SILVA2020\n6-panel string, 100 kS/s windows\nstandard / full / partial shading,\nshort circuit, arc', fc='#E8F1FA', fs=6.5)
box(ax, 0.1, 0.5, 3.4, 1.9, 'La Réunion: 4 kW rooftop plant\nhourly means; shading labels\non line 1, line 2 never shaded', fc='#E5F5EC', fs=6.5)
box(ax, 4.2, 2.6, 3.2, 2.0, 'Site-specific healthy reference\nfitted on an independent healthy\ncalibration subset only:\nP$_{ref}$, I$_{ref}$, V$_{ref}$ (G, T$_a$)', fc='#FCE9C7', fs=6.4)
box(ax, 8.1, 2.6, 2.5, 2.0, 'Normalised features\nℓ = 1 − P/P$_{ref}$\nV$_{rel}$, I$_{rel}$', fc='#FCE9C7', fs=6.8, bold=True)
box(ax, 11.3, 5.2, 3.1, 1.5, 'Detectors: logistic,\nXGBoost, MLP', fc='#D5EFE6', fs=6.6)
box(ax, 11.3, 3.5, 3.1, 1.3, 'Baselines: performance ratio,\nthreshold on ℓ', fc='#D5EFE6', fs=6.4)
box(ax, 11.3, 1.9, 3.1, 1.2, 'Within-site and cross-site\ntransfer (disjoint test sets)', fc='#F2F2F2', fs=6.4)
box(ax, 11.3, 0.2, 3.1, 1.3, 'Calibration size, other faults,\nseverity, localisation,\nsensor-error robustness', fc='#F2F2F2', fs=6.2)
for p, q in [((3.5, 5.7), (4.2, 4.2)), ((3.5, 1.5), (4.2, 3.0)), ((7.4, 3.6), (8.1, 3.6)), ((10.6, 4.2), (11.3, 5.6)), ((10.6, 3.6), (11.3, 4.1)), ((12.85, 3.5), (12.85, 3.1)), ((12.85, 1.9), (12.85, 1.5))]: arr(ax, p, q)
fig.savefig(os.path.join(FIG, 'fig01_workflow.png'), bbox_inches='tight'); fig.savefig(os.path.join(FIG, 'fig01_workflow.pdf'), bbox_inches='tight'); plt.close(fig)
# ---------------- Fig 2 datasets
fig, axs = plt.subplots(1, 3, figsize=(W2, 2.5))
axs[0].hist(WN.G, bins=30, color=C['ml'], alpha=0.8); axs[0].set_xlabel('G (W m$^{-2}$), Brazil windows'); axs[0].set_ylabel('Windows (G ≥ 300)'); panel(axs[0], 'a')
axs[1].hist(RN.G, bins=30, color=C['hyb'], alpha=0.8); axs[1].set_xlabel('GTI (W m$^{-2}$), Réunion hours'); axs[1].set_ylabel('Hours (G ≥ 300)'); panel(axs[1], 'b')
cn = [int((WN.cls == c).sum()) for c in ('Standard', 'Full_Shading', 'Partial_shading')]; axs[2].bar(['Brazil\nstandard', 'Brazil\nfull', 'Brazil\npartial', 'Réunion\nhealthy', 'Réunion\nshaded'], cn + [int((RN.y == 0).sum()), int((RN.y == 1).sum())], color=[C['grey'], C['fault'], C['phys'], C['grey'], C['fault']]); axs[2].set_yscale('log'); axs[2].set_ylabel('Samples (log scale)'); axs[2].tick_params(axis='x', labelsize=6.3); panel(axs[2], 'c')
fig.tight_layout(); save(fig, 'fig02_datasets')
# ---------------- Fig 3 signatures (independent healthy samples; short circuit and arc added)
fig, axs = plt.subplots(1, 3, figsize=(W2, 3.0))
groups = [('Brazil\nstd.\n(test)', WBN[(WBN.cls == 'Standard') & (WBN.split == 'test')], C['grey']), ('Brazil\nfull', WBN[WBN.cls == 'Full_Shading'], C['fault']), ('Brazil\npartial', WBN[WBN.cls == 'Partial_shading'], C['phys']), ('Brazil\nshort\ncircuit', WBN[WBN.cls == 'Short_circuit'], C['purple']), ('Brazil\narc', WBN[WBN.cls == 'Electric_arc'], C['l2']),
          ('Réunion\nhealthy\n(2023)', RN[(RN.y == 0) & (RN.split == 'test')], C['grey']), ('Réunion\nshaded', RN[RN.y == 1], C['fault'])]
for ax, (col, lab, s) in zip(axs, (('loss', 'Relative loss ℓ (–)', 'a'), ('Vrel', 'Relative voltage V$_{rel}$ (–)', 'b'), ('Irel', 'Relative current I$_{rel}$ (–)', 'c'))):
    bp = ax.boxplot([g[col].values for _, g, _ in groups], tick_labels=[n for n, _, _ in groups], showfliers=False, patch_artist=True, medianprops=dict(color='k'))
    for p_, (_, _, c) in zip(bp['boxes'], groups): p_.set_facecolor(c); p_.set_alpha(0.75)
    ax.axhline(1.0 if col != 'loss' else 0.0, color='k', lw=0.5, ls=':'); ax.set_ylabel(lab); ax.tick_params(axis='x', labelsize=5.4); panel(ax, s)
fig.tight_layout(); save(fig, 'fig03_signatures')
# ---------------- Fig 4 / 5 AUC bars
def barauc(ax, d, models, fsets, labs, cols):
    w = 0.8 / len(fsets)
    for k, (fs, lb, c) in enumerate(zip(fsets, labs, cols)):
        v = [d[f'{m} | {fs}']['auc'] for m in models]; lo = [d[f'{m} | {fs}']['auc'] - d[f'{m} | {fs}']['auc_ci'][0] for m in models]; hi = [d[f'{m} | {fs}']['auc_ci'][1] - d[f'{m} | {fs}']['auc'] for m in models]
        ax.bar(np.arange(len(models)) + k * w - 0.4 + w / 2, v, w, yerr=[lo, hi], capsize=1.5, color=c, label=lb, error_kw=dict(lw=0.6))
    ax.set_xticks(range(len(models))); ax.set_xticklabels(models); ax.set_ylabel('ROC-AUC'); ax.set_ylim(0.4, 1.02)
FSN = [Rw, N, L, G]; FL = ['raw', 'normalised', 'loss only', 'normalised + G,T']; FC = [C['grey'], C['hyb'], C['phys'], C['ml']]; MD = ['logreg', 'xgb', 'mlp']
fig, axs = plt.subplots(1, 2, figsize=(W2, 2.7), sharey=True)
barauc(axs[0], M['A_within_brazil'], MD, FSN, FL, FC); axs[0].set_title('Within Brazil (cycle-blocked chronological split)', fontsize=7.3); panel(axs[0], 'a'); axs[0].legend(frameon=False, fontsize=6, ncol=2, loc='lower left')
barauc(axs[1], M['B_within_reunion'], MD, FSN, FL, FC); axs[1].set_title('Within Réunion (leave-fault-day-out, reference refitted per fold)', fontsize=7.0); panel(axs[1], 'b'); axs[1].set_ylabel('')
fig.tight_layout(); save(fig, 'fig04_within_site')
fig, axs = plt.subplots(1, 2, figsize=(W2, 2.7), sharey=True)
barauc(axs[0], M['C_brazil_to_reunion'], MD, FSN[:3], FL[:3], FC[:3]); axs[0].set_title('Train Brazil → test Réunion', fontsize=7.3); panel(axs[0], 'a'); axs[0].axhline(0.5, color='k', lw=0.5, ls=':')
barauc(axs[1], M['D_reunion_to_brazil'], MD, FSN[:3], FL[:3], FC[:3]); axs[1].set_title('Train Réunion → test Brazil (independent test split)', fontsize=7.3); panel(axs[1], 'b'); axs[1].set_ylabel(''); axs[1].axhline(0.5, color='k', lw=0.5, ls=':'); axs[0].set_ylim(0.4, 1.12); axs[0].legend(frameon=False, fontsize=6.3, loc='upper left', ncol=3)
fig.tight_layout(); save(fig, 'fig05_cross_site')
# ---------------- Fig 6 calibration-size sensitivity
fig, axs = plt.subplots(2, 2, figsize=(W2, 4.6))
for j, (d, ttl, xl) in enumerate((('B_to_R', 'Train Brazil → test Réunion', 'Healthy Réunion hours used for the reference'), ('R_to_B', 'Train Réunion → test Brazil', 'Healthy Brazilian cycles used for the reference (6 windows each)'))):
    c = CAL[d]; xs = c['sizes']; ax = axs[0, j]
    for key, lb, col in ((f'xgb | {N}', 'XGBoost, normalised', C['hyb']), (f'logreg | {L}', 'Logistic, loss only', C['phys'])):
        m_ = [c['random'][str(n)][key]['mean'] for n in xs]; lo = [c['random'][str(n)][key]['lo'] for n in xs]; hi = [c['random'][str(n)][key]['hi'] for n in xs]
        ax.plot(xs, m_, 'o-', ms=3, color=col, label=lb); ax.fill_between(xs, lo, hi, color=col, alpha=0.2, lw=0)
    ax.set_xscale('log'); ax.set_ylabel('ROC-AUC (mean, 95% range)'); ax.set_title(ttl, fontsize=7.3); ax.set_ylim(0.6 if j == 1 else 0.85, 1.0); panel(ax, 'ab'[j]); ax.legend(frameon=False, fontsize=6.3, loc='lower right')
    ax = axs[1, j]
    ax.plot(xs, [c['random'][str(n)]['rule_fpr']['mean'] * 100 for n in xs], 's-', ms=3, color=C['fault'], label='False-positive rate (%)')
    ax.fill_between(xs, [c['random'][str(n)]['rule_fpr']['lo'] * 100 for n in xs], [c['random'][str(n)]['rule_fpr']['hi'] * 100 for n in xs], color=C['fault'], alpha=0.2, lw=0)
    ax.plot(xs, [c['random'][str(n)]['rule_recall']['mean'] * 100 for n in xs], '^-', ms=3, color=C['ml'], label='Recall (%)')
    ax.fill_between(xs, [c['random'][str(n)]['rule_recall']['lo'] * 100 for n in xs], [c['random'][str(n)]['rule_recall']['hi'] * 100 for n in xs], color=C['ml'], alpha=0.2, lw=0)
    ax.set_xscale('log'); ax.set_xlabel(xl); ax.set_ylabel('Threshold rule on ℓ (%)'); panel(ax, 'cd'[j]); ax.legend(frameon=False, fontsize=6.3, loc='center right')
fig.tight_layout(); save(fig, 'fig06_calibration')
# ---------------- Fig 7 severity
fig, axs = plt.subplots(1, 2, figsize=(W2, 2.7), gridspec_kw=dict(width_ratios=[1, 1.1])); sv = WN[WN.cls.isin(['Full_Shading', 'Partial_shading'])]
axs[0].hist(sv[sv.cls == 'Partial_shading'].loss * 100, bins=40, alpha=0.7, color=C['phys'], label='Partial'); axs[0].hist(sv[sv.cls == 'Full_Shading'].loss * 100, bins=40, alpha=0.7, color=C['fault'], label='Full'); axs[0].set_xlabel('Relative loss ℓ (%), Brazil'); axs[0].set_ylabel('Windows'); axs[0].legend(frameon=False); panel(axs[0], 'a')
fc = RN[RN.y == 1].assign(g=lambda d: d.fault_code.map(lambda c: {2: '2.x', 3: '3.x', 4: '4'}[int(c)]))
bp = axs[1].boxplot([fc[fc.g == g].loss.values * 100 for g in ('2.x', '3.x', '4')], tick_labels=['Whole modules\n(2.x)', 'Module portion\n(3.x)', 'Intermittent\n(4)'], patch_artist=True, medianprops=dict(color='k'))
for p_ in bp['boxes']: p_.set_facecolor(C['fault']); p_.set_alpha(0.75)
axs[1].set_ylabel('Relative loss ℓ (%), Réunion'); axs[1].tick_params(axis='x', labelsize=6.5); panel(axs[1], 'b'); fig.tight_layout(); save(fig, 'fig07_severity')
# ---------------- Fig 8 localisation with 95 % block-bootstrap intervals
fig, ax = plt.subplots(figsize=(W1 * 1.7, 2.8)); fl = ['G,T only', 'means + G,T', 'ripple only (std/min/max)', 'all window features']; xx = np.arange(4)
for k, (nm, lb, c, off) in enumerate((('loc_full', 'Full shading', C['fault'], -0.2), ('loc_partial', 'Partial shading', C['phys'], 0.2))):
    v = [LOC[nm][f]['xgb']['bal_acc'] for f in fl]; lo = [LOC[nm][f]['xgb']['bal_acc'] - LOC[nm][f]['xgb']['ci'][0] for f in fl]; hi = [LOC[nm][f]['xgb']['ci'][1] - LOC[nm][f]['xgb']['bal_acc'] for f in fl]
    ax.bar(xx + off, v, 0.4, yerr=[lo, hi], capsize=2, color=c, label=lb, error_kw=dict(lw=0.7))
ax.axhline(1 / 6, color='k', ls='--', lw=0.8, label='Chance (1/6)'); ax.set_xticks(xx); ax.set_xticklabels(['G, T', 'Means +\nG, T', 'Ripple', 'All window\nfeatures'], fontsize=6.8); ax.set_ylabel('Balanced accuracy (6 panels)'); ax.set_ylim(0, 0.35); ax.legend(frameon=False, fontsize=6.3, ncol=3, loc='upper left'); save(fig, 'fig08_localisation')
# ---------------- Fig 9 / 10 robustness
CFGS = [('XGBoost raw', C['grey'], 'o'), ('XGBoost normalised', C['hyb'], 's'), ('XGBoost normalised + G,T', C['ml'], '^'), ('Logistic loss only', C['phys'], 'D')]; ST = [('within_B', 'Within Brazil'), ('B_to_R', 'Brazil → Réunion'), ('R_to_B', 'Réunion → Brazil')]
def robfig(rows, name, h):
    fig, axs = plt.subplots(len(rows), 3, figsize=(W2, h), sharey='row'); axs = np.atleast_2d(axs)
    for i, (kind, levels, xl, fmt, metric) in enumerate(rows):
        for j, (st, ttl) in enumerate(ST):
            ax = axs[i, j]; res = ROB[st]
            if metric == 'auc':
                for cname, col, mk_ in CFGS:
                    ys = [res[f'{kind}|{l}'][cname]['mean'] for l in levels]; sd = [res[f'{kind}|{l}'][cname]['sd'] for l in levels]
                    if kind.endswith('noise'): ax.errorbar([l * (100 if kind[0] == 'G' else 1) for l in levels], ys, yerr=sd, fmt=mk_ + '-', ms=3, color=col, capsize=1.5, lw=0.9, label=cname)
                    else: ax.plot([l * (100 if kind[0] == 'G' else 1) for l in levels], ys, mk_ + '-', ms=3, color=col, lw=0.9, label=cname)
                ax.axhline(0.5, color='k', lw=0.4, ls=':')
                if j == 0: ax.set_ylabel('ROC-AUC')
            else:
                for cname, col, mk_ in (('rule FPR', C['fault'], 's'), ('rule recall', C['ml'], '^')):
                    ax.plot([l * 100 for l in levels], [res[f'{kind}|{l}'][cname]['mean'] * 100 for l in levels], mk_ + '-', ms=3, color=col, lw=0.9, label='False-positive rate' if cname == 'rule FPR' else 'Recall')
                if j == 0: ax.set_ylabel('Threshold rule on ℓ (%)')
            ax.set_xlabel(xl); ax.axvline(0, color='k', lw=0.3)
            if i == 0: ax.set_title(ttl, fontsize=7.3)
            panel(ax, 'abcdefghi'[i * 3 + j])
    axs[0, 0].legend(frameon=False, fontsize=5.6, loc='lower left'); fig.tight_layout(); save(fig, name)
robfig([('G_noise', [0.01, 0.02, 0.05, 0.10, 0.20], 'Irradiance random error σ$_G$ (%, multiplicative)', None, 'auc'), ('T_noise', [0.5, 1, 2, 5], 'Temperature random error σ$_T$ (°C, additive)', None, 'auc')], 'fig09_robust_random', 4.6)
robfig([('G_bias', [-0.10, -0.05, -0.02, 0.02, 0.05, 0.10], 'Irradiance gain bias (%)', None, 'auc'), ('T_bias', [-5, -2, -1, 1, 2, 5], 'Temperature offset (°C)', None, 'auc')], 'fig10_robust_bias', 4.6)
# ---------------- Fig 11 SHAP
sh = M['F_mean_abs_shap_brazil']; o = sorted(sh, key=sh.get); lab = {'loss': 'Relative loss ℓ', 'Vrel': 'V$_{rel}$', 'Irel': 'I$_{rel}$', 'G': 'G', 'Ta': 'T$_a$'}
fig, ax = plt.subplots(figsize=(W1 * 1.3, 2.3)); ax.barh([lab[k] for k in o], [sh[k] for k in o], color=C['ml']); ax.set_xlabel('Mean |SHAP| (log-odds), XGBoost, within Brazil'); save(fig, 'fig11_shap')
print('figures done')
