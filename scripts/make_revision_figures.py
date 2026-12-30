"""Figures 4, 5, 6, 11, S3 and S5 of the revised manuscript, drawn from the evidence package and the
tables written by recompute_stats.py (--save). Usage:
    python scripts/make_revision_figures.py evidence/ stats/ figs/
"""
import sys, os
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

EV, ST, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9, 'legend.fontsize': 8,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titlelocation': 'left', 'legend.frameon': False, 'savefig.dpi': 300, 'savefig.bbox': 'tight'})
INK, GREY, BLUE, ORNG = '#0b0b0b', '#6B6B6B', '#1f5fbf', '#d9622b'
MAIN = ['Ridge', 'RF', 'XGBoost', 'LightGBM', 'LightGBM-Mono', 'CatBoost', 'GPR', 'MLP', 'PhysSips', 'PhysSips+LGBM']
NICE = {'RF': 'Random forest', 'GPR': 'GPR'}
def letter(ax, s, dx=-0.16, dy=1.04):
    ax.text(dx, dy, f'({s})', transform=ax.transAxes, fontsize=10, weight='bold', va='bottom', ha='left')

dat = pd.read_csv(os.path.join(EV, 'data_clean.csv'))
oof = pd.read_csv(os.path.join(EV, 'oof_predictions.csv.gz')).merge(dat[['row_id', 'MOF', 'family', 'T', 'P', 'Q']], on='row_id')
UMOF = list(dict.fromkeys(dat.MOF)); FAM = dat.drop_duplicates('MOF').set_index('MOF').family
CT = pd.read_csv(os.path.join(ST, 'contrasts.csv')); AD = pd.read_csv(os.path.join(ST, 'ad.csv'))
DIST = pd.read_csv(os.path.join(ST, 'ad_distance.csv')).set_index('MOF'); SEEDS = pd.read_csv(os.path.join(ST, 'seeds.csv'))
oof['ae'] = (oof.ln1p_true - oof.ln1p_pred).abs()
PM = oof[(oof.setting == 'main') & (oof.seed_or_repeat == 42)].groupby(['protocol', 'model', 'MOF']).ae.mean()

# ---------------------------------------------------------------- Fig. 4: paired contrasts
SHOW = [('Ridge', 'primary'), ('Sips (P, T only)', 'primary'), ('LightGBM-Mono (P, T only)', 'primary'), ('RF', 'exploratory'),
        ('XGBoost', 'exploratory'), ('LightGBM-Mono', 'exploratory'), ('CatBoost', 'exploratory'), ('GPR', 'exploratory'),
        ('MLP', 'exploratory'), ('PhysSips+LGBM', 'exploratory')]
LAB = {'RF': 'Random forest', 'LightGBM-Mono': 'LightGBM-Mono (all inputs)', 'LightGBM-Mono (P, T only)': 'LightGBM-Mono (P, T only)'}
fig, axs = plt.subplots(1, 2, figsize=(6.5, 3.4), sharey=True, layout='constrained')
for ax, (prot, est, ttl) in zip(axs, [('LOGO', 'equal-MOF', 'Leave-one-MOF-out: equal-MOF mean, 15 MOFs resampled'),
                                      ('LOFO', 'equal-family', 'Leave-one-family-out: equal-family mean, 8 families resampled')]):
    for i, (vs, st) in enumerate(SHOW):
        r = CT[(CT.protocol == prot) & (CT.estimand == est) & (CT.vs == vs) & (CT.set == st)].iloc[0]
        c = INK if st == 'primary' else GREY
        ax.plot([r.ci_lo, r.ci_hi], [i, i], color=c, lw=1.3)
        ax.scatter(r.delta, i, s=26, color=c, zorder=3, marker='D' if st == 'primary' else 'o')
    ax.axvline(0, color=GREY, lw=0.8, ls=':'); ax.set_yticks(range(len(SHOW))); ax.set_yticklabels([LAB.get(v, v) for v, _ in SHOW])
    ax.invert_yaxis(); ax.set_title(ttl.split(': ')[0] + '\n' + ttl.split(': ')[1], fontsize=8)
    ax.set_xlabel('Δ log-MAE (PhysSips − comparator)'); ax.margins(x=0.06)
    ax.axhline(2.5, color='#d9d9d9', lw=0.8)
letter(axs[0], 'a', dx=-0.6, dy=1.16); letter(axs[1], 'b', dx=-0.1, dy=1.16)
fig.legend(handles=[Line2D([], [], ls='', marker='D', color=INK, label='primary contrast (pre-specified, Holm over 3)'),
                    Line2D([], [], ls='', marker='o', color=GREY, label='exploratory contrast (Holm over 16)'),
                    Line2D([], [], color=INK, lw=1.3, label='95% cluster-bootstrap interval, unadjusted')], loc='outside lower center', ncols=2)
fig.savefig(os.path.join(OUT, 'F_paired_effects_forest.png')); plt.close(fig)

# ---------------------------------------------------------------- Fig. 5: equal-MOF error per fitting seed
fig, axs = plt.subplots(1, 2, figsize=(6.5, 3.2), sharey=True, layout='constrained')
rng = np.random.default_rng(1)
for ax, prot, ttl in zip(axs, ['LOGO', 'LOFO'], ['Leave-one-MOF-out', 'Leave-one-family-out']):
    for i, m in enumerate(MAIN):
        s = SEEDS[(SEEDS.protocol == prot) & (SEEDS.model == m)]
        other = s[s.seed != 42].equal_MOF.values; base = s[s.seed == 42].equal_MOF.values[0]
        y = i + np.linspace(-0.22, 0.22, len(other))
        c = BLUE if m.startswith('PhysSips') else GREY
        ax.scatter(other, y, s=12, facecolor='white', edgecolor=c, lw=0.9, zorder=3)
        ax.scatter(base, i, s=30, marker='D', color=c, zorder=4)
    ax.set_yticks(range(len(MAIN))); ax.set_yticklabels([NICE.get(m, m) for m in MAIN]); ax.invert_yaxis()
    ax.set_xlabel('Equal-MOF log-MAE (lower = better)'); ax.set_title(ttl); ax.margins(x=0.05)
    ax.grid(axis='x', color='#ececec', lw=0.6); ax.set_axisbelow(True)
letter(axs[0], 'a', dx=-0.42, dy=1.08); letter(axs[1], 'b', dx=-0.08, dy=1.08)
fig.legend(handles=[Line2D([], [], ls='', marker='D', color=GREY, label='base seed (42)'),
                    Line2D([], [], ls='', marker='o', mfc='white', mec=GREY, label='five further fitting seeds (tuning fixed)')],
           loc='outside lower center', ncols=2)
fig.savefig(os.path.join(OUT, 'F6_seed_robustness_v4.png')); plt.close(fig)

# ---------------------------------------------------------------- Fig. 6 and Fig. S5: distance vs error
FAMS = list(dict.fromkeys(FAM[UMOF])); FMK = dict(zip(FAMS, ['o', 's', '^', 'D', 'v', 'P', 'X', '<']))
NUM = {m: i + 1 for i, m in enumerate(sorted(UMOF, key=str.lower))}
def pfmt(p):
    return 'p$_{Holm}$ < 0.001' if p < 0.001 else f'p$_{{Holm}}$ = {p:.3f}'
def ad_panel(ax, prot, m, label_pts):
    d = DIST[f'dist_{prot}']; e = PM.loc[(prot, m)]
    for mof in UMOF:
        ax.scatter(d[mof], e[mof], marker=FMK[FAM[mof]], s=26, facecolor=BLUE if m == 'PhysSips' else GREY, edgecolor='white', lw=0.4, zorder=3)
        if label_pts:
            ax.annotate(str(NUM[mof]), (d[mof], e[mof]), xytext=(3, 2), textcoords='offset points', fontsize=6, color=INK)
    r = AD[(AD.protocol == prot) & (AD.model == m)].iloc[0]
    ax.set_yscale('log'); ax.set_xscale('symlog', linthresh=1); ax.set_xlim(-0.1, 11)
    ax.set_xticks([0, 0.5, 1, 2, 5, 10]); ax.set_xticklabels(['0', '0.5', '1', '2', '5', '10'])
    ax.set_yticks([0.01, 0.1, 1]); ax.set_yticklabels(['0.01', '0.1', '1']); ax.set_ylim(0.008, 4)
    ax.set_title(f'{NICE.get(m, m)} ({prot})\nρ = {r.rho:.2f}, {pfmt(r.p_holm)}', fontsize=7)
fam_handles = [Line2D([], [], ls='', marker=FMK[f], color=GREY, label=f) for f in FAMS]
for name, models, rows_ in [('F4_applicability_domain_v5.png', ['Ridge', 'LightGBM-Mono', 'MLP', 'PhysSips'], 2),
                            ('S5_applicability_domain_all.png', MAIN, 4)]:
    if rows_ == 2:
        fig, axs = plt.subplots(2, 4, figsize=(6.5, 3.9), sharex=True, sharey=True, layout='constrained')
        grid = [(p, m) for p in ['LOGO', 'LOFO'] for m in models]
    else:
        fig, axs = plt.subplots(4, 5, figsize=(6.4, 6.8), sharex=True, sharey=True, layout='constrained')
        grid = [(p, m) for p in ['LOGO', 'LOFO'] for m in models]
    for k, (ax, (p, m)) in enumerate(zip(axs.flat, grid)):
        ad_panel(ax, p, m, label_pts=False)
        if rows_ == 4: ax.set_title(ax.get_title(loc='left'), fontsize=6.3, loc='left')
        letter(ax, 'abcdefghijklmnopqrst'[k], dx=-0.34 if rows_ == 2 else -0.36, dy=1.2)
    for ax in axs[:, 0]: ax.set_ylabel('Per-MOF log-MAE')
    for ax in axs[-1, :]: ax.set_xlabel('Distance (std. units)', fontsize=8)
    fig.legend(handles=fam_handles, loc='outside lower center', ncols=4, fontsize=7)
    fig.savefig(os.path.join(OUT, name)); plt.close(fig)

# ---------------------------------------------------------------- Fig. 11: same-source held-out IRMOFs, both PV recipes
ex = pd.read_csv(os.path.join(EV, 'external_predictions.csv'))
EXM = [('PhysSips', BLUE, '-'), ('PhysSips+LGBM', ORNG, '-'), ('CatBoost', '#2b8a3e', '--'), ('RF', '#7b3294', ':')]
MOFS = ['IRMOF-1', 'IRMOF-3', 'IRMOF-6', 'IRMOF-11']
EXT = pd.read_csv(os.path.join(ST, 'external.csv'))
fig, axs = plt.subplots(2, 4, figsize=(6.5, 3.9), sharex=True, layout='constrained')
for i, (pv, lab) in enumerate([('PV_A', 'literature PV'), ('PV_B', 'scaled PV')]):
    for j, mof in enumerate(MOFS):
        ax = axs[i, j]; g = ex[(ex.pv_version == pv) & (ex.MOF == mof)]
        meas = g[g.model == 'PhysSips'].sort_values('P')
        ax.scatter(meas.P, meas.y_true, s=10, color=INK, zorder=4, label='measured (NIST/ARPA-E)')
        for m, c, ls in EXM:
            s = g[g.model == m].sort_values('P'); ax.plot(s.P, s.y_pred.clip(lower=0), color=c, ls=ls, lw=1.2, label=NICE.get(m, m))
        ax.set_xscale('log'); ax.set_ylim(0, 26)
        e = EXT[(EXT.pv_version == pv) & (EXT.MOF == mof)].set_index('model').log_MAE
        ax.set_title(f'{mof}, {lab}', fontsize=7.5)
        ax.text(0.97, 0.04, f'log-MAE\nPhysSips {e["PhysSips"]:.2f}\nCatBoost {e["CatBoost"]:.2f}', transform=ax.transAxes, ha='right', va='bottom', fontsize=6.5, color=INK)
        letter(ax, 'abcdefgh'[4 * i + j], dx=-0.2, dy=1.06)
        if j == 0: ax.set_ylabel('CO₂ uptake (mmol g⁻¹)')
        if i == 1: ax.set_xlabel('Pressure (bar)')
h, l = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc='outside lower center', ncols=5, fontsize=7)
fig.savefig(os.path.join(OUT, 'F_external_IRMOF_isotherms.png')); plt.close(fig)

# ---------------------------------------------------------------- Fig. S3: multi-temperature MOFs, distinct colour and marker per T
TC = {298: ('#0072B2', 'o'), 303: ('#E69F00', 's'), 308: ('#009E73', '^'), 313: ('#CC79A7', 'D')}
MT = ['Bio-MOF-1', 'Bio-MOF-1 (TBA+)', 'Bio-MOF-1 (TEA+)', 'Bio-MOF-1 (TMA+)', 'Bio-MOF-11']
fig, axs = plt.subplots(2, 3, figsize=(6.5, 4.4), layout='constrained')
lg = oof[(oof.protocol == 'LOGO') & (oof.setting == 'main') & (oof.seed_or_repeat == 42)]
for k, mof in enumerate(MT):
    ax = axs.flat[k]
    for T, (c, mk) in TC.items():
        s = lg[(lg.MOF == mof) & (lg['T'] == T)]
        if s.empty: continue
        meas = s[s.model == 'PhysSips'].sort_values('P')
        ax.scatter(meas.P, meas.Q, s=9, marker=mk, facecolor='white', edgecolor=c, lw=0.8, zorder=3)
        for m, ls in [('PhysSips', '-'), ('LightGBM-Mono', '--')]:
            q = s[s.model == m].sort_values('P'); ax.plot(q.P, np.expm1(q.ln1p_pred), color=c, ls=ls, lw=1.1)
    ax.set_xscale('log'); ax.set_title(mof.replace('+', '⁺'), fontsize=8); letter(ax, 'abcde'[k], dx=-0.2, dy=1.06)
    ax.set_xlabel('Pressure (bar)'); ax.set_ylabel('CO₂ uptake (mmol g⁻¹)')
axs.flat[5].axis('off')
hand = [Line2D([], [], ls='', marker=TC[T][1], mfc='white', mec=TC[T][0], label=f'{T} K, measured') for T in TC] + \
       [Line2D([], [], color=GREY, ls='-', label='PhysSips (held-out MOF)'), Line2D([], [], color=GREY, ls='--', label='LightGBM-Mono (held-out MOF)')]
axs.flat[5].legend(handles=hand, loc='center', fontsize=8)
fig.savefig(os.path.join(OUT, 'S2_multitemperature_isotherms.png')); plt.close(fig)
print('figures written to', OUT)

# ---------------------------------------------------------------- Fig. 8: empirical residual bands (table parsed from the v6 run, residual_bands_table.csv)
from matplotlib.ticker import NullFormatter
UQ = pd.read_csv(os.path.join(EV, 'residual_bands_table.csv'))
M = ['PhysSips', 'PhysSips+LGBM', 'LightGBM-Mono', 'Ridge']; COL = {'PhysSips': BLUE, 'PhysSips+LGBM': ORNG, 'LightGBM-Mono': '#6B6B6B', 'Ridge': '#2b8a3e'}
MK = {'group-max': 'o', 'pooled-point': 's'}
fig, axs = plt.subplots(2, 2, figsize=(6.5, 5.6), layout='constrained')
for j, prot in enumerate(['LOGO', 'LOFO']):
    ax = axs[0, j]; d = UQ[UQ.protocol == prot]
    for i, m in enumerate(M):
        for sc, off in [('group-max', -0.12), ('pooled-point', 0.12)]:
            for nom in [0.8, 0.9]:
                r = d[(d.model == m) & (d.score == sc) & (d.nominal == nom)].iloc[0]
                x = i + off + (0.05 if nom == 0.9 else -0.05)
                if np.isinf(r.width):
                    ax.scatter(x, 1.035, marker='^', s=26, facecolor='white', edgecolor=COL[m], lw=1, zorder=3)
                else:
                    ax.scatter(x, r.cov_eqMOF, marker=MK[sc], s=26, facecolor=COL[m] if nom == 0.9 else 'white', edgecolor=COL[m], lw=1, zorder=3)
    for h_ in (0.8, 0.9): ax.axhline(h_, color=GREY, ls=':', lw=0.8)
    ax.set_xticks(range(4)); ax.set_xticklabels(['PhysSips', 'PhysSips\n+LGBM', 'LightGBM-\nMono', 'Ridge'])
    ax.set_ylim(0.55, 1.07); ax.set_yticks([0.6, 0.7, 0.8, 0.9, 1.0]); ax.set_ylabel('Equal-MOF coverage')
    ax.set_title({'LOGO': 'Leave-one-MOF-out (14 calibration MOFs)', 'LOFO': 'Leave-one-family-out (7 calibration families)'}[prot])
    letter(ax, 'ab'[j], dx=-0.16, dy=1.06)
    ax2 = axs[1, j]
    for m in M:
        for sc in MK:
            for nom in [0.8, 0.9]:
                r = d[(d.model == m) & (d.score == sc) & (d.nominal == nom)].iloc[0]
                if np.isinf(r.width): continue
                ax2.scatter(r.width, r.cov_eqMOF, marker=MK[sc], s=26, facecolor=COL[m] if nom == 0.9 else 'white', edgecolor=COL[m], lw=1, zorder=3)
    ax2.set_xscale('log'); ax2.set_xticks([1, 2, 5, 10, 20]); ax2.set_xticklabels(['1', '2', '5', '10', '20']); ax2.xaxis.set_minor_formatter(NullFormatter())
    ax2.set_xlabel('Median band width (mmol g⁻¹)'); ax2.set_ylabel('Equal-MOF coverage'); ax2.set_ylim(0.55, 1.03); ax2.set_xlim(0.7, 25)
    for h_ in (0.8, 0.9): ax2.axhline(h_, color=GREY, ls=':', lw=0.8)
    letter(ax2, 'cd'[j], dx=-0.16, dy=1.04)
h = [Line2D([], [], ls='', marker='o', mfc=COL[m], mec=COL[m], label=m) for m in M] + [
    Line2D([], [], ls='', marker='o', mfc=INK, mec=INK, label='group-max score'), Line2D([], [], ls='', marker='s', mfc=INK, mec=INK, label='pooled-point score'),
    Line2D([], [], ls='', marker='o', mfc=INK, mec=INK, label='90% target (filled)'), Line2D([], [], ls='', marker='o', mfc='white', mec=INK, label='80% target (open)'),
    Line2D([], [], ls='', marker='^', mfc='white', mec=INK, label='unbounded band (no coverage)')]
fig.legend(handles=h, loc='outside lower center', ncols=5, fontsize=7)
fig.savefig(os.path.join(OUT, 'F_interval_coverage.png')); plt.close(fig)
print('Fig. 8 written')
