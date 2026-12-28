"""Capacity of C12 to C15 (group 4) and C33, C34 (group 3). usage: python code/plot_group4.py data results"""
import sys, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
P, O = sys.argv[1].rstrip('/') + '/', sys.argv[2].rstrip('/') + '/'
r = pd.read_csv(P + 'reference_tests.csv'); a = pd.read_csv(P + 'ageing_cycles.csv', low_memory=False)
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False})
fig, ax = plt.subplots(2, 3, figsize=(7.2, 4.4), sharex=True, sharey=True)
for x, c, t in zip(ax.T.ravel(), ['C12', 'C14', 'C13', 'C15', 'C33', 'C34'], ['143 A, 0.1 Hz'] * 2 + ['143 A, 1 Hz'] * 2 + ['111 A, 1 Hz'] * 2):
    f = a[a.cell == c]; q = r[r.cell == c]; x.plot(f.age_cycle, f.Q_charged_Ah.rolling(5, center=True).median(), color='#9A9A9A', lw=1, label='fast charge, every cycle')
    for m, fc, l in ((~q.discharge_fault, '#1F5FA8', 'reference charge 0.5C, clean test'), (q.discharge_fault, 'white', 'reference charge 0.5C, discharges removed')):
        x.plot(q.ageing_cycles_before[m], q.Q_charge_0p5C_Ah[m], 'o', ms=3.5, mfc=fc, mec='#1F5FA8', mew=.8, label=l)
    x.set_title(f'{c}: {t}', loc='left', fontsize=9); x.set_ylim(15, 58)
for x in ax[1]: x.set_xlabel('Ageing cycles')
for x in ax[:, 0]: x.set_ylabel('Charge (Ah)')
h, l = ax[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc='upper center', ncol=3, frameon=False); fig.tight_layout(rect=(0, 0, 1, .94)); fig.savefig(O + 'capacity_C12_C15_C33_C34.png', dpi=200)
