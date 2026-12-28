"""List of the cycles of C23 and C24 (5 Hz pulses) in which the cycler counted 3 to 14 % less charge than in the
neighbouring cycles, although time and voltage of the fast charge and the discharge are the same. Nothing is removed:
in C24 the lower level agrees with the discharge of the same cycle (balance 1.004), the usual level is too high (0.955).
Usage: python code/flag_charge_counter.py data      (safe to run twice)"""
import sys
import numpy as np, pandas as pd
P = sys.argv[1].rstrip('/') + '/'
LIMIT = 1.03      # C19 and C20 (1 Hz) scatter by up to 3 % around one level; C23 and C24 have two separate levels
out = []
for c in ('C23', 'C24'):
    f = pd.read_parquet(P + f'fast_charge_curves/{c}.parquet', columns=['age_cycle', 'part', 'Q_Ah', 't_s'])
    f = f[f.part.astype(str).str.startswith('puls')]; R = []
    for n, p in f.groupby('age_cycle'):
        t, q = p.sort_values('t_s')[['t_s', 'Q_Ah']].values.T
        if len(t) < 20 or t.max() < 600: continue
        k = min(t.max(), 1500) // 100 * 100; k = k - 100 if k == t.max() else k
        R.append((n, (np.interp(k, t, q) - np.interp(100, t, q)) / (k - 100) * 3600))
    r = pd.DataFrame(R, columns=['age_cycle', 'mean_current_recorded_A']); level = r.mean_current_recorded_A.rolling(101, center=True, min_periods=20).quantile(.8)
    r['neighbour_level_over_recorded'] = (level / r.mean_current_recorded_A).round(4); r = r[r.neighbour_level_over_recorded.between(LIMIT, 1.5)]; r.insert(0, 'cell', c); out.append(r)
out = pd.concat(out); out['mean_current_recorded_A'] = out.mean_current_recorded_A.round(2); out.to_csv(P + 'charge_counter_two_levels.csv', index=False)
print(out.groupby('cell').agg(n=('age_cycle', 'size'), low=('neighbour_level_over_recorded', 'min'), high=('neighbour_level_over_recorded', 'max')))
