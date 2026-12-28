"""Figure of the group 1 cells: usable capacity at 2C against ageing cycles. usage: python code/plot_group1.py data results"""
import sys
import pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'xtick.labelsize': 8, 'ytick.labelsize': 8})
a = pd.read_csv(sys.argv[1] + '/ageing_cycles.csv'); z = pd.read_csv(sys.argv[1] + '/cells.csv').set_index('cell')
fig, ax = plt.subplots(figsize=(7.2, 3.6)); C = {'C3': '#0b2f5b', 'C4': '#1f5fa8', 'C5': '#6fa8dc', 'C6': '#b35806', 'C7': '#8c1d18', 'C8': '#d1495b', 'C9': '#e0a030'}; L = {}
for c in [x for x in z.index if z.group[x] == 1]:
    g = a[(a.cell == c) & a.Q_charged_clock_Ah.notna()]; cc = z.charging[c].startswith('constant')
    ax.plot(g.age_cycle, g.Q_charged_clock_Ah.rolling(5, center=True, min_periods=1).median(), color=C.get(c, '#444444'), lw=1.6, ls='-' if cc else '--', label=f"{c}  {'constant 100 A' if cc else 'pulses 200 A, 1 Hz'}, {z.drive_cycle[c]}")
ax.set_xlabel('Ageing cycles'); ax.set_ylabel('Charge of the fast charge, 2.8 to 4.3 V (Ah)'); ax.set_ylim(0, 46); ax.set_xlim(0, 2950); ax.legend(frameon=False, fontsize=8, loc='lower left')
fig.tight_layout(); fig.savefig(sys.argv[2] + '/capacity_group1.png', dpi=300)
