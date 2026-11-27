"""Discharges to 2.0 V with 3 h rest, one figure per rate: measured, TDFN (companion paper) and MT-TDFN.
argv: mt1C mt2C tdfn1C tdfn2C  -> fig_cc_1C.pdf, fig_cc_2C.pdf"""
import sys, json, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
OUT = '/home/claude/p11/tex/figures/'
INK = '#2b2b2b'; MUTE = '#8a8a85'; MEAS = '#eb6834'; MT = '#2a78d6'
plt.rcParams.update({'font.size': 8, 'axes.edgecolor': MUTE, 'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK,
                     'axes.grid': True, 'grid.color': '#e6e6e2', 'grid.linewidth': 0.5, 'axes.spines.top': False,
                     'axes.spines.right': False, 'lines.linewidth': 1.2, 'legend.frameon': False, 'legend.fontsize': 6.5, 'pdf.fonttype': 42})
d = pd.read_pickle('/home/claude/p11/work/FC4680_block_B.pkl'); t = d.t.values; V = d.V.values; I = d.I.values; T = d['T'].values
SEG = {'1C': (5485.5, 9080.0), '2C': (27866.6, 29571.2)}
M = {'1C': json.load(open(sys.argv[1])), '2C': json.load(open(sys.argv[2]))}
B = {'1C': json.load(open(sys.argv[3])), '2C': json.load(open(sys.argv[4]))}
for c in ('1C', '2C'):
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.6))
    t0, t1 = SEG[c]; m = (t >= t0) & (t <= t1); tt = t[m]
    Q = np.r_[0, np.cumsum(-I[m][1:] * np.diff(tt))] / 3600
    r = M[c]; b = B[c]
    ax[0].plot(Q, V[m], color=MEAS, lw=2.4, alpha=0.45, label=f'measured, {Q[-1]:.2f} A h')
    ax[0].plot(b['Q'], b['V'], ':', color=MUTE, lw=1.3, label=f'TDFN, {b["Ah"]:.2f} A h')
    ax[0].plot(r['Q'], r['V'], '--', color=MT, lw=1.2, label=f'MT-TDFN, {r["Ah"]:.2f} A h')
    mr = (t > t1) & (t < t1 + 10800); tr = t[mr] - t1
    ax[1].plot(tr[tr > 0.04], V[mr][tr > 0.04], color=MEAS, lw=2.4, alpha=0.45, label='measured')
    tb = np.array(b['tr']); ax[1].plot(tb[tb > 0.04], np.array(b['Vr'])[tb > 0.04], ':', color=MUTE, lw=1.3, label='TDFN')
    trm = np.array(r['tr']); ax[1].plot(trm[trm > 0.04], np.array(r['Vr'])[trm > 0.04], '--', color=MT, lw=1.2, label='MT-TDFN')
    mt = (t >= t0 - 10) & (t < t1 + 10800)
    ax[2].plot(t[mt] - t0, T[mt] - T[mt][0], color=MEAS, lw=2.4, alpha=0.45, label='measured, can')
    tq = np.r_[b['t'], np.array(b['tr']) + b['t'][-1]]; Tq = np.r_[b['Tcan'], b['Tcan_r']]
    ax[2].plot(tq, Tq - Tq[0], ':', color=MUTE, lw=1.3, label='TDFN, can node')
    tm = np.r_[r['t'], np.array(r['tr']) + r['t'][-1]]; Tm = np.r_[r['Tcan'], r['Tcan_r']]
    ax[2].plot(tm, Tm - Tm[0], '--', color=MT, lw=1.2, label='MT-TDFN, can node')
    ax[0].set_xlabel('charge delivered (A h)'); ax[0].set_ylabel('voltage (V)'); ax[0].set_ylim(1.95, 3.3); ax[0].legend(loc='lower left')
    ax[1].set_xscale('log'); ax[1].set_xlim(0.04, 1.2e4); ax[1].set_xlabel('time after cut-off at 2.0 V (s)'); ax[1].set_ylabel('voltage (V)'); ax[1].legend(loc='upper left')
    ax[2].set_xlabel('time from start of discharge (s)'); ax[2].set_ylabel('can temperature rise (K)'); ax[2].legend(loc='upper right')
    ax[2].set_xlim(-200, (t1 - t0) + 6000)
    for a, l, ttl in zip(ax, 'abc', ('voltage', 'relaxation after cut-off', 'can temperature')):
        a.set_title(f'({l}) {ttl}, {c}', loc='left', fontweight='bold', fontsize=8)
    plt.tight_layout(w_pad=0.8)
    plt.savefig(OUT + f'fig_cc_{c}.pdf'); plt.savefig(OUT + f'fig_cc_{c}.png', dpi=150); plt.close()
print('ok')
