"""Discharges to 2.0 V at 1C and 2C with 3 h rest: measured vs MT-TDFN. argv: file1C file2C"""
import sys, json, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
OUT = '/home/claude/p11/tex/figures/'
INK = '#2b2b2b'; MUTE = '#8a8a85'; CR = {'1C': '#2a78d6', '2C': '#eb6834'}
plt.rcParams.update({'font.size': 8, 'axes.edgecolor': MUTE, 'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK,
                     'axes.grid': True, 'grid.color': '#e6e6e2', 'grid.linewidth': 0.5, 'axes.spines.top': False,
                     'axes.spines.right': False, 'lines.linewidth': 1.2, 'legend.frameon': False, 'legend.fontsize': 6.5, 'pdf.fonttype': 42})
d = pd.read_pickle('/home/claude/p11/work/FC4680_block_B.pkl'); t = d.t.values; V = d.V.values; I = d.I.values; T = d['T'].values
SEG = {'1C': (5485.5, 9080.0), '2C': (27866.6, 29571.2)}
M = {'1C': json.load(open(sys.argv[1])), '2C': json.load(open(sys.argv[2]))}
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.7))
for c in ('1C', '2C'):
    t0, t1 = SEG[c]; m = (t >= t0) & (t <= t1); tt = t[m]
    Q = np.r_[0, np.cumsum(-I[m][1:] * np.diff(tt))] / 3600
    r = M[c]; col = CR[c]
    ax[0].plot(Q, V[m], color=col, lw=2.2, alpha=0.35, label=f'measured {c}, {Q[-1]:.2f} A h')
    ax[0].plot(r['Q'], r['V'], '--', color=col, lw=1.1, label=f'MT-TDFN {c}, {r["Ah"]:.2f} A h')
    mr = (t > t1) & (t < t1 + 10800); tr = t[mr] - t1
    ax[1].plot(tr[tr > 0.04], V[mr][tr > 0.04], color=col, lw=2.2, alpha=0.35, label=f'measured {c}')
    trm = np.array(r['tr']); ax[1].plot(trm[trm > 0.04], np.array(r['Vr'])[trm > 0.04], '--', color=col, lw=1.1, label=f'MT-TDFN {c}')
    mt = (t >= t0 - 10) & (t < t1 + 10800)
    ax[2].plot(t[mt] - t0, T[mt] - T[mt][0], color=col, lw=2.2, alpha=0.35, label=f'measured {c}')
    tm = np.r_[r['t'], np.array(r['tr']) + r['t'][-1]]; Tm = np.r_[r['Tcan'], r['Tcan_r']]
    ax[2].plot(tm, Tm - Tm[0], '--', color=col, lw=1.1, label=f'MT-TDFN {c}')
ax[0].set_xlabel('charge delivered (A h)'); ax[0].set_ylabel('voltage (V)'); ax[0].set_ylim(1.95, 3.3); ax[0].legend(loc='lower left', fontsize=5.8)
ax[1].set_xscale('log'); ax[1].set_xlim(0.04, 1.2e4); ax[1].set_xlabel('time after cut-off at 2.0 V (s)'); ax[1].set_ylabel('voltage (V)'); ax[1].legend(loc='upper left', fontsize=5.8)
ax[2].set_xlabel('time from start of discharge (s)'); ax[2].set_ylabel('can temperature rise (K)'); ax[2].legend(loc='upper right', fontsize=5.8)
for a, l in zip(ax, 'abc'):
    a.text(-0.02, 1.02, f'({l})', transform=a.transAxes, ha='right', va='bottom', fontweight='bold', fontsize=8)
plt.tight_layout(w_pad=0.8)
plt.savefig(OUT + 'fig_cc.pdf'); plt.savefig(OUT + 'fig_cc.png', dpi=150); print('ok')
