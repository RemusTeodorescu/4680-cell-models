#!/usr/bin/env python3
"""Adds C12 to C15 (group 4) and C33, C34 (group 3) to the dataset. Stage 1 is extract_folder.py (reads the workbooks).
The same rules as for C17 to C32 (build_dataset.assemble); then the discharge values of cycles with a faulty discharge and
exact duplicate records are removed, as in remove_faulty_records.py, and the rows are added to the common tables.
usage: python code/build_group4.py WORKDIR data      (safe to run twice: the rows of these cells are replaced)"""
import os, sys, shutil, tempfile
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_dataset as B
CH = {'C12': 'pulsed 143 A, 7 s on 3 s off (0.1 Hz)', 'C13': 'pulsed 143 A, 0.7 s on 0.3 s off (1 Hz)', 'C14': 'pulsed 143 A, 7 s on 3 s off (0.1 Hz)',
      'C15': 'pulsed 143 A, 0.7 s on 0.3 s off (1 Hz)', 'C33': 'pulsed 111 A, 0.9 s on 0.1 s off (1 Hz)', 'C34': 'pulsed 111 A, 0.9 s on 0.1 s off (1 Hz)'}
R_D = 'discharge charge of a cycle with faulty discharge current'; R_U = 'exact duplicate record'


_detect = B.detect_faults


def detect_faults(S, cell):
    """Rules 1 and 2 of build_dataset, and rule 2b: a constant-current discharge in a reference test whose recorded mean
    current differs by more than 10 % from the programmed one (C13: 100 A programmed, about 1.3 A recorded)."""
    S = _detect(S, cell); m = S.rpt_step & (S.type == 'CC DChg') & (S.plan_I > 0) & (S.fault == '') & (S.n > 20)
    m &= (S.I_mean.abs() - S.plan_I).abs() > .1 * S.plan_I
    S.loc[m, 'fault'] = 'current wrong (recorded current differs by more than 10 % from the programmed current)'
    return S


def main(work, out):
    B.detect_faults = detect_faults
    cells = [c for c in CH if os.path.isdir(os.path.join(work, c))]; tmp = tempfile.mkdtemp()
    B.CELLS = cells; B.CHARGING.update(CH); B.GROUP.update({c: 3 if c in ('C33', 'C34') else 4 for c in CH}); B.SETPOINT.update({c: 25 if c in ('C33', 'C34') else np.nan for c in CH})
    B.assemble(work, tmp); log = []
    for c in cells:                                                                    # exact duplicates
        f = f'{tmp}/reference_tests/{c}.parquet'; d = pd.read_parquet(f); u = d.duplicated()
        if u.any(): log.append((c, 'reference_tests', 'records', int(d.cycles_before[u].min()), int(d.cycles_before[u].max()), int(u.sum()), R_U)); d = d[~u]
        d.to_parquet(f, index=False, compression='zstd', compression_level=19)
        for k in ('fast_charge_curves', 'fast_charge_0p1s', 'steps'):
            g = f'{tmp}/{k}/{c}.parquet'; pd.read_parquet(g).to_parquet(g, index=False, compression='zstd', compression_level=19)
    a = pd.read_csv(f'{tmp}/ageing_cycles.csv', low_memory=False); bad = a.fault.notna() & a.Q_discharged_Ah.notna()
    for c, g in a[bad].groupby('cell'): log.append((c, 'ageing_cycles.csv', 'Q_discharged_Ah, balance', int(g.age_cycle.min()), int(g.age_cycle.max()), len(g), R_D))
    a.loc[bad, ['Q_discharged_Ah', 'balance']] = np.nan
    z = pd.read_csv(f'{tmp}/cells.csv'); z['drive_cycle'] = 'WLTP'
    new = {'cells.csv': z, 'reference_tests.csv': pd.read_csv(f'{tmp}/reference_tests.csv'), 'ageing_cycles.csv': a, 'removed_periods.csv': pd.read_csv(f'{tmp}/removed_periods.csv'),
           'removed_faulty_records.csv': pd.DataFrame(log, columns=['cell', 'file', 'what', 'ageing_cycle_first', 'ageing_cycle_last', 'values', 'reason'])}
    for f, d in new.items():
        o = pd.read_csv(f'{out}/{f}', low_memory=False, dtype=str); o = o[~o.cell.isin(cells)]; d = d.reindex(columns=o.columns); d.to_csv(f'{tmp}/x.csv', index=False, float_format='%.4f' if f != 'cells.csv' else '%.3f'); d = pd.read_csv(f'{tmp}/x.csv', dtype=str)
        o = pd.concat([o, d], ignore_index=True); o['_k'] = o.cell.str[1:].astype(int); o.sort_values('_k', kind='stable').drop(columns='_k').to_csv(f'{out}/{f}', index=False)
    for k in ('reference_tests', 'fast_charge_curves', 'fast_charge_0p1s', 'steps'):
        for c in cells: shutil.copy(f'{tmp}/{k}/{c}.parquet', f'{out}/{k}/{c}.parquet')
    shutil.rmtree(tmp); print(z.T.to_string())


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2].rstrip('/'))
