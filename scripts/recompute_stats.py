"""Recompute the inferential statistics of the manuscript from the released evidence package.

Usage:  python scripts/recompute_stats.py evidence/            (prints every result)
        python scripts/recompute_stats.py evidence/ --save out/ (also writes the tables as CSV)

Inputs (all in the evidence package): data_clean.csv, oof_predictions.csv.gz, external_predictions.csv.
Nothing is refitted: every number comes from the stored out-of-fold predictions, so the results are
conditional on those predictions. Random draws use numpy default_rng(42).
"""
import sys, os, itertools
import numpy as np, pandas as pd
from scipy import stats

EV = sys.argv[1] if len(sys.argv) > 1 else 'evidence/'
SAVE = sys.argv[sys.argv.index('--save') + 1] if '--save' in sys.argv else None
B, NPERM, SEED = 2000, 20000, 42
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 500)

dat = pd.read_csv(os.path.join(EV, 'data_clean.csv'))
oof = pd.read_csv(os.path.join(EV, 'oof_predictions.csv.gz'))
oof = oof.merge(dat[['row_id', 'MOF', 'family', 'T', 'P', 'Q', 'Additions']], on='row_id')
oof['ae'] = (oof.ln1p_true - oof.ln1p_pred).abs()
UMOF = list(dict.fromkeys(dat.MOF)); FAM = dat.drop_duplicates('MOF').set_index('MOF').family
UFAM = list(dict.fromkeys(FAM[UMOF])); FIDX = np.array([UFAM.index(FAM[m]) for m in UMOF])
MAIN = ['Ridge', 'RF', 'XGBoost', 'LightGBM', 'LightGBM-Mono', 'CatBoost', 'GPR', 'MLP', 'PhysSips', 'PhysSips+LGBM']
pm = oof.groupby(['protocol', 'setting', 'model', 'seed_or_repeat', 'MOF']).ae.mean()
out = {}

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for i, j in enumerate(o):
        run = max(run, (m - i) * p[j]); adj[j] = min(1.0, run)
    return adj

def per_mof(prot, model, setting='main', seed=42):
    return pm.loc[(prot, setting, model, seed)].reindex(UMOF).values

def fam_mean(v):
    return np.bincount(FIDX, weights=v, minlength=len(UFAM)) / np.bincount(FIDX, minlength=len(UFAM))

def signflip_p(d):
    d = np.asarray(d, float); signs = np.array(list(itertools.product([-1, 1], repeat=len(d))))
    return float((np.abs((signs * d).mean(1)) >= abs(d.mean()) - 1e-12).mean())

# ---------------------------------------------------------------- 1. accuracy table
rows = []
for prot in ['LOGO', 'LOFO', 'LOSO', 'LOCO']:
    for m in MAIN:
        v = per_mof(prot, m)
        rows.append(dict(protocol=prot, model=m, equal_MOF=v.mean(), equal_family=fam_mean(v).mean(), median=np.median(v), worst=v.max(),
                         worst_MOF=UMOF[int(v.argmax())]))
ACC = pd.DataFrame(rows); out['accuracy'] = ACC
print('=== 1. Equal-MOF and equal-family log-MAE (base seed) ==='); print(ACC.round(4).to_string(index=False))

# ---------------------------------------------------------------- 2. paired contrasts
PRIM = [('Ridge', 'main'), ('Sips (P, T only)', 'physical baseline'), ('LightGBM-Mono (P, T only)', 'condition-only baseline')]
EXPL = [(m, 'main') for m in MAIN if m not in ('PhysSips', 'Ridge')] + \
       [(v, 'physical baseline') for v in ['Langmuir (P, T only)', 'Sips + SA/PV capacity', 'PhysSips without chemistry', 'PhysSips, n = 1',
                                          'PhysSips, no T term', 'PhysSips, capacity from SA only']] + \
       [(c, 'condition-only baseline') for c in ['Ridge (P, T only)', 'MLP (P, T only)']]
rng = np.random.default_rng(SEED)
DRAW = {'MOF': rng.integers(0, len(UMOF), (B, len(UMOF))), 'family': rng.integers(0, len(UFAM), (B, len(UFAM)))}
nF = np.bincount(FIDX)
rows = []
for prot, est, unit in [('LOGO', 'equal-MOF', 'MOF'), ('LOGO', 'equal-family', 'family'), ('LOFO', 'equal-family', 'family'), ('LOFO', 'equal-MOF', 'family')]:
    a = per_mof(prot, 'PhysSips')
    for st, lst in [('primary', PRIM), ('exploratory', EXPL)]:
        for name, setting in lst:
            d = a - per_mof(prot, name, setting)                       # per-MOF differences
            dF = fam_mean(d); sF = np.bincount(FIDX, weights=d)
            if est == 'equal-MOF' and unit == 'MOF':
                obs, boot, units = d.mean(), d[DRAW['MOF']].mean(1), d
            elif est == 'equal-family':
                obs, boot, units = dF.mean(), dF[DRAW['family']].mean(1), dF
            else:                                                       # equal-MOF statistic, families resampled
                obs, boot, units = d.mean(), sF[DRAW['family']].sum(1) / nF[DRAW['family']].sum(1), dF
            p = min(1.0, 2 * (min((boot <= 0).sum(), (boot >= 0).sum()) + 1) / (B + 1))
            rows.append(dict(protocol=prot, estimand=est, resampled=unit, set=st, vs=name, delta=obs, ci_lo=np.percentile(boot, 2.5),
                             ci_hi=np.percentile(boot, 97.5), p_boot=p, p_signflip=signflip_p(units), better=int((units < 0).sum()), n_units=len(units)))
CT = pd.DataFrame(rows)
for k, g in CT.groupby(['protocol', 'estimand', 'set'], sort=False):
    CT.loc[g.index, 'p_boot_holm'] = holm(g.p_boot); CT.loc[g.index, 'p_signflip_holm'] = holm(g.p_signflip)
out['contrasts'] = CT
print('\n=== 2. PhysSips minus comparator (negative favours PhysSips); Holm within each protocol x estimand x set ===')
print(CT.round(4).to_string(index=False))
for n_units in (15, 8, 5, 4):
    pmin = 2 / 2 ** n_units
    print(f'smallest attainable two-sided sign-flip p with {n_units} units: {pmin:.6f}; '
          f'after Holm over 3: {min(1, 3 * pmin):.4f}; over {len(EXPL)}: {min(1, len(EXPL) * pmin):.4f}')

# ---------------------------------------------------------------- 3. Friedman, Wilcoxon, Nemenyi
print('\n=== 3. Friedman over ten models (unit = MOF under LOGO, family under LOFO) ===')
FR = []
for prot in ['LOGO', 'LOFO']:
    mat = np.column_stack([per_mof(prot, m) if prot == 'LOGO' else fam_mean(per_mof(prot, m)) for m in MAIN])
    fr = stats.friedmanchisquare(*mat.T); N, k = mat.shape
    R = stats.rankdata(mat, axis=1).mean(0)
    se = np.sqrt(k * (k + 1) / (6 * N))
    nem = [(MAIN[i], MAIN[j], float(stats.studentized_range.sf(abs(R[i] - R[j]) / se * np.sqrt(2), k, np.inf)))
           for i in range(k) for j in range(i + 1, k)]
    nmin = min(nem, key=lambda t: t[2])
    wil = [stats.wilcoxon(mat[:, MAIN.index('PhysSips')], mat[:, MAIN.index(m)], zero_method='zsplit').pvalue for m in MAIN if m != 'PhysSips']
    print(f'{prot}: chi2 = {fr.statistic:.4f}, df = {k - 1}, p = {fr.pvalue:.4f}, blocks = {N}; mean rank PhysSips = {R[MAIN.index("PhysSips")]:.2f}; '
          f'smallest Nemenyi p = {nmin[2]:.4f} ({nmin[0]} vs {nmin[1]}); Wilcoxon-Holm min = {holm(wil).min():.4f}')
    FR.append(dict(protocol=prot, chi2=fr.statistic, p=fr.pvalue, blocks=N, nemenyi_min_p=nmin[2], **{f'rank_{m}': r for m, r in zip(MAIN, R)}))
out['friedman'] = pd.DataFrame(FR)

# ---------------------------------------------------------------- 4. influence of MOF-177 and of each family
print('\n=== 4. Influence (LOGO, equal-MOF): removing MOF-177 or one family from the evaluation ===')
rows = []
for prot in ['LOGO', 'LOFO']:
    for drop in ['none', 'MOF-177'] + UFAM:
        keep = np.array([(m != drop) if drop == 'MOF-177' else (FAM[m] != drop) for m in UMOF]) if drop != 'none' else np.ones(len(UMOF), bool)
        r = dict(protocol=prot, dropped=drop)
        for m in ['PhysSips', 'Ridge', 'MLP', 'LightGBM-Mono', 'PhysSips+LGBM']:
            r[m] = per_mof(prot, m)[keep].mean()
        rows.append(r)
INF = pd.DataFrame(rows)
for c in ['Ridge', 'MLP', 'LightGBM-Mono']:
    INF[f'PhysSips-{c}'] = INF['PhysSips'] - INF[c]
out['influence'] = INF; print(INF.round(4).to_string(index=False))
for prot in ['LOGO', 'LOFO']:
    a, b = INF[(INF.protocol == prot) & (INF.dropped == 'none')].iloc[0], INF[(INF.protocol == prot) & (INF.dropped == 'MOF-177')].iloc[0]
    for c in ['Ridge', 'MLP']:
        print(f'{prot} PhysSips-{c}: {a[f"PhysSips-{c}"]:.4f} with MOF-177, {b[f"PhysSips-{c}"]:.4f} without; '
              f'share of the observed advantage lost = {100 * (1 - b[f"PhysSips-{c}"] / a[f"PhysSips-{c}"]):.1f}%')

# ---------------------------------------------------------------- 5. fitting seeds, equal-MOF
SEEDS = [42, 0, 1, 2, 3, 4]
rows = [dict(protocol=p, model=m, seed=s, equal_MOF=per_mof(p, m, 'main', s).mean()) for p in ['LOGO', 'LOFO'] for m in MAIN for s in SEEDS]
SD = pd.DataFrame(rows); out['seeds'] = SD
print('\n=== 5. Equal-MOF log-MAE per fitting seed ===')
print(SD.pivot_table(index=['protocol', 'model'], columns='seed', values='equal_MOF')[SEEDS].round(3).to_string())

# ---------------------------------------------------------------- 6. applicability domain
D = dat.drop_duplicates('MOF').set_index('MOF')
desc = pd.DataFrame({'lnSA': np.log(D.SA), 'lnPV': np.log(D.PV), 'EN': D.EN, 'rad': D.ionic_radius, 'OMS': D.OMS, 'polar': D.polar_fg})
COLS = ['lnSA', 'lnPV', 'EN', 'rad', 'OMS', 'polar']
def nn_dist(m, prot):
    tr = [x for x in UMOF if (x != m if prot == 'LOGO' else FAM[x] != FAM[m])]
    X = desc.loc[tr, COLS]; mu, sd = X.mean(), X.std().replace(0, 1)
    return float(np.sqrt((((X - mu) / sd - (desc.loc[m, COLS] - mu) / sd) ** 2).sum(axis=1)).min())
DIST = {p: np.array([nn_dist(m, p) for m in UMOF]) for p in ['LOGO', 'LOFO']}
def spearman_rows(x, Y):                                   # x: (n,), Y: (r, n) -> Spearman of x with each row of Y
    rx = stats.rankdata(x); rY = np.apply_along_axis(stats.rankdata, 1, Y)
    rx = (rx - rx.mean()) / rx.std(); rY = (rY - rY.mean(1, keepdims=True)) / rY.std(1, keepdims=True)
    return (rY * rx).mean(1)
rng = np.random.default_rng(SEED); rows = []
PERM8 = np.array(list(itertools.permutations(range(len(UFAM)))))
for prot in ['LOGO', 'LOFO']:
    d = DIST[prot]
    for m in MAIN:
        e = per_mof(prot, m); rho = stats.spearmanr(d, e).statistic
        perm = spearman_rows(d, np.array([rng.permutation(e) for _ in range(NPERM)]))
        p_perm = ((np.abs(perm) >= abs(rho) - 1e-12).sum() + 1) / (NPERM + 1)
        if prot == 'LOGO':
            idx = rng.integers(0, len(UMOF), (B, len(UMOF)))
        else:
            fs = rng.integers(0, len(UFAM), (B, len(UFAM)))
            idx = [np.concatenate([np.where(FIDX == f)[0] for f in row]) for row in fs]
        bs = [stats.spearmanr(d[i], e[i]).statistic for i in idx if np.unique(d[i]).size > 2]
        fd, fe = fam_mean(d), fam_mean(e); rf = stats.spearmanr(fd, fe).statistic
        allr = spearman_rows(fd, fe[PERM8]); pf = float((np.abs(allr) >= abs(rf) - 1e-12).mean())
        rows.append(dict(protocol=prot, model=m, rho=rho, p_perm=p_perm, ci_lo=np.nanpercentile(bs, 2.5), ci_hi=np.nanpercentile(bs, 97.5),
                         rho_family=rf, p_family_exact=pf))
AD = pd.DataFrame(rows)
for prot, g in AD.groupby('protocol'):
    AD.loc[g.index, 'p_holm'] = holm(g.p_perm); AD.loc[g.index, 'p_family_holm'] = holm(g.p_family_exact)
out['ad'] = AD; out['ad_distance'] = pd.DataFrame({'MOF': UMOF, 'family': FAM[UMOF].values, 'dist_LOGO': DIST['LOGO'], 'dist_LOFO': DIST['LOFO']})
print('\n=== 6. Distance to nearest training MOF vs per-MOF log-MAE (Spearman); family-level = 8 family means, exact permutation ===')
print(out['ad_distance'].round(3).to_string(index=False)); print(AD.round(4).to_string(index=False))
print(f'smallest attainable exact two-sided p at family level: {2 / len(PERM8):.6f}')

# ---------------------------------------------------------------- 7. same-row interpolation on the random-CV test rows
print('\n=== 7. Same-row interpolation: eligible rows (inside the training pressure range of their isotherm) per repeat and fold ===')
rcv = oof[(oof.protocol == 'Random5CV') & (oof.model == 'Ridge')][['row_id', 'seed_or_repeat']]
fm = pd.read_csv(os.path.join(EV, 'fold_manifest.csv.gz')); fm = fm[fm.protocol == 'Random5CV']
iso = dat.assign(iso=dat.MOF + '|' + dat['T'].astype(str) + '|' + dat.Additions.fillna('').astype(str)).set_index('row_id')
lnq = np.log1p(iso.Q); lP = np.log10(iso.P)
rows, elig_all = [], []
for (rep, fold), g in fm.groupby(['repeat', 'outer_fold']):
    test = set(g.row_id); n_el = 0
    for r in g.row_id:
        tr = iso[(iso.iso == iso.loc[r, 'iso']) & (~iso.index.isin(test))]
        if len(tr) >= 2 and tr.P.min() <= iso.loc[r, 'P'] <= tr.P.max():   # inclusive, as in the notebook
            o = np.argsort(lP[tr.index].values)
            pred = np.interp(lP[r], lP[tr.index].values[o], lnq[tr.index].values[o])
            elig_all.append(dict(repeat=rep, row_id=r, MOF=iso.loc[r, 'MOF'], interp=pred)); n_el += 1
    rows.append(dict(repeat=rep, fold=fold, test_rows=len(test), eligible=n_el))
EL = pd.DataFrame(rows); print(EL.to_string(index=False))
print(EL.groupby('repeat')[['test_rows', 'eligible']].sum().assign(frac=lambda x: x.eligible / x.test_rows).round(4).to_string())
EA = pd.DataFrame(elig_all); EA['y'] = lnq[EA.row_id].values; EA['ae'] = (EA.y - EA.interp).abs()
REP_OF = {r: i for i, r in enumerate(sorted(EA.repeat.unique()))}
res = []
for rep, g in EA.groupby('repeat'):
    res.append(dict(repeat=rep, method='interpolation of ln(1+q)', equal_MOF=g.groupby('MOF').ae.mean().mean(), pooled=g.ae.mean()))
    for m in MAIN:
        p_ = oof[(oof.protocol == 'Random5CV') & (oof.model == m) & (oof.seed_or_repeat == REP_OF[rep])].set_index('row_id')
        e_ = (p_.loc[g.row_id, 'ln1p_true'] - p_.loc[g.row_id, 'ln1p_pred']).abs().values
        res.append(dict(repeat=rep, method=m, equal_MOF=pd.Series(e_).groupby(g.MOF.values).mean().mean(), pooled=e_.mean()))
IP = pd.DataFrame(res).groupby('method', sort=False)[['equal_MOF', 'pooled']].agg(['mean', 'std'])
out['interp'] = IP.reset_index(); print(IP.round(4).to_string())

# ---------------------------------------------------------------- 8. same-source held-out IRMOFs
ex = pd.read_csv(os.path.join(EV, 'external_predictions.csv'))
ex['ae'] = (np.log1p(ex.y_true) - np.log1p(ex.y_pred.clip(lower=0))).abs(); ex['abs_err'] = (ex.y_true - ex.y_pred.clip(lower=0)).abs()
EX = ex.groupby(['pv_version', 'model', 'MOF']).agg(log_MAE=('ae', 'mean'), MAE=('abs_err', 'mean'), n=('ae', 'size'), P_max=('P', 'max')).reset_index()
out['external'] = EX
print('\n=== 8. Same-source held-out IRMOFs: per-MOF log-MAE (PV_A = literature, PV_B = scaled) ===')
print(EX.pivot_table(index='model', columns=['pv_version', 'MOF'], values='log_MAE').round(3).to_string())
print(EX.groupby(['pv_version', 'model'])[['log_MAE', 'MAE']].mean().unstack(0).round(3).to_string())
print(EX.groupby(['pv_version', 'MOF'])[['n', 'P_max']].first().to_string())

if SAVE:
    os.makedirs(SAVE, exist_ok=True)
    for k, v in out.items():
        v.to_csv(os.path.join(SAVE, f'{k}.csv'), index=False)
    print('saved', list(out))
