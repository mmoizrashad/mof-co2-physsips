# Redraw of Fig. 3 from the tabulated v6 results (Table 3, Table S4, Table 6); legend moved outside the axes.
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, numpy as np
plt.rcParams['font.family'] = 'DejaVu Sans'
GREY, BLUE, ORNG, INK, GRID = '#52514e', '#2a78d6', '#eb6834', '#0b0b0b', '#e6e5e2'
M = ['Ridge', 'RF', 'XGBoost', 'LightGBM', 'LightGBM-Mono', 'CatBoost', 'GPR', 'MLP', 'PhysSips', 'PhysSips+LGBM']
rand = [0.150, 0.048, 0.021, 0.022, 0.035, 0.018, 0.007, 0.022, 0.080, 0.053]
logo = {'Ridge': [0.318]*6, 'RF': [0.426,0.413,0.415,0.415,0.405,0.415], 'XGBoost': [0.415,0.388,0.411,0.379,0.374,0.424],
        'LightGBM': [0.401,0.385,0.388,0.389,0.422,0.386], 'LightGBM-Mono': [0.388,0.400,0.388,0.398,0.422,0.399],
        'CatBoost': [0.420,0.407,0.420,0.426,0.419,0.393], 'GPR': [0.515]*6, 'MLP': [0.360,0.391,0.253,0.348,0.308,0.334],
        'PhysSips': [0.237]*6, 'PhysSips+LGBM': [0.234,0.232,0.235,0.236,0.235,0.236]}
lofo = {'Ridge': [0.325]*6, 'RF': [0.537,0.532,0.529,0.537,0.541,0.529], 'XGBoost': [0.484,0.476,0.480,0.448,0.446,0.497],
        'LightGBM': [0.492,0.525,0.496,0.588,0.599,0.508], 'LightGBM-Mono': [0.531,0.530,0.532,0.640,0.631,0.538],
        'CatBoost': [0.474,0.426,0.472,0.429,0.485,0.413], 'GPR': [0.662]*6, 'MLP': [0.263,0.723,0.410,0.284,0.461,0.440],
        'PhysSips': [0.248]*6, 'PhysSips+LGBM': [0.304,0.304,0.305,0.302,0.305,0.307]}
base = [('Sips (P, T only)', 0.275, 0.300), ('LightGBM-Mono (P, T only)', 0.285, 0.395)]
INTERP = 0.0075
fig, ax = plt.subplots(figsize=(7.2, 5.4))
for i, m in enumerate(M):
    ax.scatter(rand[i], i - 0.25, s=34, color=GREY, edgecolor='white', linewidth=1, zorder=3, label='Random 5-fold (row split)' if i == 0 else None)
    for d, col, off, lab in [(logo, BLUE, 0.0, 'Leave-one-MOF-out'), (lofo, ORNG, 0.25, 'Leave-one-family-out')]:
        v = np.array(d[m]); yy = i + off
        ax.plot([v.min(), v.max()], [yy, yy], color=col, lw=2, alpha=0.5, solid_capstyle='round')
        ax.scatter(v.mean(), yy, s=34, color=col, edgecolor='white', linewidth=1, zorder=3, label=lab if i == 0 else None)
n = len(M)
for k, (lab, a, b) in enumerate(base):
    y0 = n + 0.4 + k
    ax.scatter(a, y0, s=34, facecolor='white', edgecolor=BLUE, linewidth=1.5, zorder=3, label='Baseline, base seed (open markers)' if k == 0 else None)
    ax.scatter(b, y0 + 0.25, s=34, facecolor='white', edgecolor=ORNG, linewidth=1.5, zorder=3)
ax.axhline(n - 0.1, color=GRID, lw=1)
ax.axvline(INTERP, color=INK, ls='--', lw=1, label='Same-row interpolation (random split, interior rows)')
ax.set_yticks(list(range(n)) + [n + 0.525 + k for k in range(len(base))]); ax.set_yticklabels(M + [b[0] for b in base])
ax.invert_yaxis(); ax.grid(axis='x', color=GRID); ax.set_axisbelow(True)
for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
ax.set_xlabel('Equal-MOF mean log-MAE  (lower is better)')
ax.set_title('Error of each model under three validation protocols', fontsize=10, loc='left')
fig.legend(*ax.get_legend_handles_labels(), loc='lower center', ncol=2, frameon=False, fontsize=8)
fig.tight_layout(rect=(0, 0.11, 1, 1))
fig.savefig('figs/F3_protocol_comparison_v5.png', dpi=300)
