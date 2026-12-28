"""Second cleaning step (run after build_dataset.py): removes values that are contradicted by an independent
measurement of the same cell. No value is removed because of capacity, lithium loss or an ageing model.
Usage: python code/remove_faulty_records.py data      (safe to run twice)"""
import sys, os
import numpy as np, pandas as pd
P = sys.argv[1].rstrip('/') + '/'
END = 10**6
T_BAD = {'C29': (2523, 2859), 'C30': (1, 2329), 'C32': (0, END)}   # ageing cycles; thermocouple not in contact
FAST_BAD = {'C32': (2013, END)}                                   # recorded fast-charge current 4/3 of the real one
REF_BAD = {'C27': (550, END)}                                     # 0.5C reference charge too high
R_T = 'temperature: sensor not in contact (no response of the pulse voltage, no warming in the fast charge)'
R_F = 'ageing cycle: recorded current 4/3 of the real current (voltage curve of the fast charge stretched by 0.75)'
R_R = 'reference charge too high (16 % step against the fast charge of the same cell)'
R_D = 'discharge charge of a cycle with faulty discharge current'
R_U = 'exact duplicate record'
log = []
def add(c, table, what, a, b, k, why):
    if k: log.append((c, table, what, a, b, int(k), why))
def inside(s, rng): return (s >= rng[0]) & (s <= rng[1])
def save(d, f): d.to_parquet(f, index=False, compression='zstd', compression_level=19)
for i in range(17, 33):
    c = f'C{i}'
    # reference tests
    f = P + f'reference_tests/{c}.parquet'; d = pd.read_parquet(f); n0 = len(d); ch = False
    u = d.duplicated()
    if u.any(): add(c, 'reference_tests', 'records', int(d.cycles_before[u].min()), int(d.cycles_before[u].max()), u.sum(), R_U); d = d[~u]; ch = True
    if c in REF_BAD:
        m = inside(d.cycles_before, REF_BAD[c]) & d.segment.astype(str).str.startswith('full charge')
        if m.any(): add(c, 'reference_tests', 'records of the full 0.5C charges', int(d.cycles_before[m].min()), int(d.cycles_before[m].max()), m.sum(), R_R); d = d[~m]; ch = True
    if c in T_BAD:
        m = inside(d.cycles_before, T_BAD[c])
        for k in [x for x in ('T_cell', 'T_cell2') if x in d and (x == 'T_cell')]:
            w = m & d[k].notna()
            if w.any(): add(c, 'reference_tests', k, int(d.cycles_before[w].min()), int(d.cycles_before[w].max()), w.sum(), R_T); d.loc[w, k] = np.nan; ch = True
    if ch: save(d, f)
    # fast charges
    for name in ('fast_charge_curves', 'fast_charge_0p1s'):
        f = P + f'{name}/{c}.parquet'
        if not os.path.exists(f): continue
        d = pd.read_parquet(f); ch = False
        if c in FAST_BAD:
            m = inside(d.age_cycle, FAST_BAD[c])
            if m.any(): add(c, name, 'records', int(d.age_cycle[m].min()), int(d.age_cycle[m].max()), m.sum(), R_F); d = d[~m]; ch = True
        if c in T_BAD:
            w = inside(d.age_cycle, T_BAD[c]) & d.T_cell.notna()
            if w.any(): add(c, name, 'T_cell', int(d.age_cycle[w].min()), int(d.age_cycle[w].max()), w.sum(), R_T); d.loc[w, 'T_cell'] = np.nan; ch = True
        if ch: save(d, f)
    # cycler steps
    f = P + f'steps/{c}.parquet'; d = pd.read_parquet(f); ch = False; seg = d.segment.astype(str); n = d.cycles_before
    d['remove_reason'] = d.remove_reason.astype(object); d['valid'] = d.valid.astype(bool)
    for rng, m, why in ((FAST_BAD, seg.str.startswith(('fast charge', 'drive cycle', 'discharge 100 A')), R_F), (REF_BAD, seg.str.startswith('full charge'), R_R)):
        if c in rng:
            w = m & inside(d.age_cycle.fillna(n) if why == R_F else n, rng[c]) & d.valid
            if w.any(): add(c, 'steps', 'valid = false', int(n[w].min()), int(n[w].max()), w.sum(), why); d.loc[w, 'valid'] = False; d.loc[w, 'remove_reason'] = why; ch = True
    if c in T_BAD:
        w = inside(n, T_BAD[c]) & d.T_mean.notna()
        if w.any(): add(c, 'steps', 'T_mean, T_min, T_max', int(n[w].min()), int(n[w].max()), w.sum(), R_T); d.loc[w, ['T_mean', 'T_min', 'T_max']] = np.nan; ch = True
    if ch: d['remove_reason'] = d.remove_reason.astype('category'); save(d, f)
# tables
f = P + 'ageing_cycles.csv'; a = pd.read_csv(f); bad = a.fault.notna() & a.Q_discharged_Ah.notna()
for c, g in a[bad].groupby('cell'): add(c, 'ageing_cycles.csv', 'Q_discharged_Ah, balance', int(g.age_cycle.min()), int(g.age_cycle.max()), len(g), R_D)
a.loc[bad, ['Q_discharged_Ah', 'balance']] = np.nan
for rng, cols, why in ((T_BAD, ['T_max_degC'], R_T), (FAST_BAD, ['Q_charged_Ah', 'fast_charge_minutes', 'balance', 'Q_discharged_Ah'], R_F)):
    for c, r in rng.items():
        w = (a.cell == c) & inside(a.age_cycle, r) & a[cols].notna().any(axis=1)
        if w.any(): add(c, 'ageing_cycles.csv', ', '.join(cols), int(a.age_cycle[w].min()), int(a.age_cycle[w].max()), w.sum(), why); a.loc[w, cols] = np.nan
a.to_csv(f, index=False)
f = P + 'reference_tests.csv'; t = pd.read_csv(f); n = t.ageing_cycles_before
for c, r in REF_BAD.items():
    w = (t.cell == c) & inside(n, r) & t.Q_charge_0p5C_Ah.notna()
    if w.any(): add(c, 'reference_tests.csv', 'Q_charge_0p5C_Ah', int(n[w].min()), int(n[w].max()), w.sum(), R_R); t.loc[w, 'Q_charge_0p5C_Ah'] = np.nan; t.loc[w, 'n_full_charges'] = 0; t.loc[w, 'charge_suspect'] = True
for c, r in T_BAD.items():
    w = (t.cell == c) & inside(n, r) & t.T_cell_rest_degC.notna()
    if w.any(): add(c, 'reference_tests.csv', 'T_cell_rest_degC', int(n[w].min()), int(n[w].max()), w.sum(), R_T); t.loc[w, 'T_cell_rest_degC'] = np.nan
t.to_csv(f, index=False)
f = P + 'cells.csv'; z = pd.read_csv(f)
for k, c in z.cell.items():
    g = t[t.cell == c]
    if c in REF_BAD: z.loc[k, 'Q_0p5C_last_Ah'] = g.Q_charge_0p5C_Ah.dropna().iloc[-1]
    if c in T_BAD: v = g.T_cell_rest_degC.dropna(); z.loc[k, 'T_cell_rest_median_degC'] = round(v.median(), 3) if len(v) else np.nan
z.to_csv(f, index=False)
if log: pd.DataFrame(log, columns=['cell', 'file', 'what', 'ageing_cycle_first', 'ageing_cycle_last', 'values', 'reason']).to_csv(P + 'removed_faulty_records.csv', index=False)
print(len(log), 'entries')
