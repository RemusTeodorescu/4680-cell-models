#!/usr/bin/env python3
"""Adds group 1 (cells C3 to C9, 35 degC chamber, no reference tests) to the dataset.
Stage 1 is extract_group1.py (reads the raw blocks). This stage checks every cycle, removes or flags faulty records and
writes the same tables as for groups 2 and 3. No value is removed or changed because of capacity or an ageing model.
usage: python code/build_group1.py EXTRACTDIR data C4 C5 ..."""
import sys, os
import numpy as np, pandas as pd
CHG = {'C3': 'constant current 100 A', 'C4': 'constant current 100 A', 'C5': 'constant current 100 A'}
DIS = {'C3': 'WLTP', 'C6': 'WLTP', 'C7': 'WLTP'}
PCC_TEXT = 'pulsed 200 A, 0.5 s on / 0.5 s off'


def load(work, c, k):
    z = np.load(os.path.join(work, f'{c}_{k}.npz')); return pd.DataFrame({v: z[v] for v in z.files})


def cell(work, c):
    s = load(work, c, 'steps'); s = s.astype({k: 'float64' for k in s.columns if s[k].dtype == 'float32'}); s = s.sort_values(['cycle', 't_start', 'step'], kind='stable').reset_index(drop=True)
    ty = s.type.astype(str); dq = s.Q_end - s.Q_start      # the kind follows the measured current: some blocks carry the wrong step label
    s['kind'] = np.select([(dq > 0) & (s.I_max > 150), dq > 0, (s.I_max > 20) | ty.str.startswith('WLTP')], ['fast charge (pulsed)', 'fast charge', 'drive cycle'], 'discharge 100 A')
    s['recorded_s'] = s.n / 10.; s['clock_s'] = s.t_end - s.t_start
    dst = np.abs(s.gap_max_s - 3600) <= 2; s['clock_s'] -= np.where(dst, 3600, 0); s['gap_max_s'] = np.where(dst, 1, s.gap_max_s)      # change to summer time, 26 March 2023
    s['lost_s'] = np.where((s.kind == 'fast charge (pulsed)') | (s.kind == 'drive cycle'), np.maximum(s.clock_s - s.recorded_s, 0), 0.)  # full seconds only: other steps differ by less than 1 s
    s['dQ'] = s.Q_end - s.Q_start; s['dQ_corr'] = s.dQ * np.where(s.recorded_s > 0, (s.recorded_s + s.lost_s) / s.recorded_s, 1.)
    if 't_back_s' not in s: s['t_back_s'] = np.where(s.t_back > 0, np.maximum(s.recorded_s - s.clock_s, 0), 0.)  # reduced tables made before this column existed
    s['fault'] = ''
    def mark(m, why): s.loc[m & (s.fault == ''), 'fault'] = why
    drive = s.kind.isin(['drive cycle', 'discharge 100 A'])
    mark(s.t_back_s > 5, 'records out of time order'); mark((s.gap_max_s > 60), 'gap of more than 60 s inside the step')
    mark(drive & (s.n >= 600) & (s.frac_lowI > .75) & (s.V_start - s.V_end > .05), 'current missing (recorded current below 1 A while the voltage falls)')
    has = s.kind.eq('discharge 100 A').groupby(s.cycle).transform('any')
    mark((s.kind == 'drive cycle') & ~has & (s.V_start > 3.95), 'current of the 100 A discharges recorded as zero')
    mark((s.kind == 'discharge 100 A') & (np.abs(s.I_mean + 100) > 1) & (s.n > 50), 'discharge current differs from 100 A'); mark((s.kind == 'fast charge') & (np.abs(s.I_mean - 100) > 1) & (s.n > 50), 'charging current differs from 100 A')
    mark((s.kind == 'fast charge (pulsed)') & ((np.abs(s.I_mean - 100) > 2) | (np.abs(s.I_max - 200) > 2)) & (s.n > 600), 'charging current differs from 200 A pulses at 50 % duty')
    g = s.groupby('cycle'); a = pd.DataFrame(dict(start=g.t_start.min(), end=g.t_end.max(), n_steps=g.size()))
    ch = s[s.dQ > 0].groupby('cycle'); di = s[drive].groupby('cycle'); fc = s[s.kind.str.startswith('fast')].groupby('cycle')
    a['Q_charged_Ah'] = fc.dQ.sum(); a['Q_discharged_Ah'] = -di.dQ.sum(); a['Q_charged_corr_Ah'] = fc.dQ_corr.sum(); a['Q_discharged_corr_Ah'] = -di.dQ_corr.sum()
    a['T_max_degC'] = g.T_max.max(); a['T_min_degC'] = g.T_min.min(); a['T_fast_charge_degC'] = s[s.kind.str.startswith('fast')].groupby('cycle').apply(lambda x: np.average(x.T_mean, weights=x.n) if x.T_mean.notna().all() else np.nan)
    a['fast_charge_minutes'] = (fc.t_end.max() - fc.t_start.min()) / 60; a['V_end_charge'] = fc.V_max.max(); a['V_end_discharge'] = di.V_min.min()
    a['balance'] = a.Q_discharged_corr_Ah / a.Q_charged_corr_Ah; a['lost_s_charge'] = fc.lost_s.sum(); a['lost_s_drive'] = s[s.kind == 'drive cycle'].groupby('cycle').lost_s.sum()
    a['dT_charge'] = fc.T_max.max() - fc.T_min.min(); a['T_jump'] = g.T_jump.max(); a['T_missing'] = g.T_missing.sum(); a['gap_before_h'] = (a.start - a.end.shift()) / 3600
    F = {i: [] for i in a.index}
    for i, w in s[s.fault != ''].groupby('cycle').fault.unique().items(): F[i] += list(w)
    for m, w in ((a.V_end_charge < 4.29, 'charge ended below 4.29 V'), (a.V_end_discharge > 2.81, 'discharge ended above 2.81 V'), ((((a.balance < .97) | (a.balance > 1.03)) & ((a.Q_charged_corr_Ah - a.Q_discharged_corr_Ah).abs() > .5)) | a.balance.isna(), 'charge balance of the cycle outside 0.97 to 1.03'),
                 (g.kind.apply(lambda k: not {'drive cycle'} <= set(k) or not any(x.startswith('fast') for x in k)), 'step missing')):
        for i in a.index[m.reindex(a.index).fillna(True).astype(bool)]: F[i].append(w)
    a['fault'] = ['; '.join(dict.fromkeys(F[i])) for i in a.index]
    a['T_fault'] = np.where((a.T_missing > 600) | a.T_max_degC.isna(), 'temperature missing', np.where(a.T_jump > 3, 'temperature jump above 3 K within 1 s', np.where(a.dT_charge < .5, 'no warming in the fast charge', '')))
    full = np.arange(a.index.min(), a.index.max() + 1); miss = sorted(set(full) - set(a.index))
    return s, a.reset_index().rename(columns={'cycle': 'age_cycle'}), miss


def ts(x): return pd.to_datetime(np.round(np.asarray(x, float), 1), unit='s')


def write(work, out, c):
    s, a, miss = cell(work, c); P = out.rstrip('/') + '/'
    fast = set(zip(s.cycle[s.kind.str.startswith('fast')], s.step[s.kind.str.startswith('fast')])); is_fast = lambda x: np.array([k in fast for k in zip(x.cyc, x.step)])      # from the measured current, not from the step label
    b = load(work, c, 'bins'); b = b[(b.kind.astype(str) == 'charge') & is_fast(b)].copy(); t0 = b.groupby('cyc').t0.transform('min')
    pq = lambda d, f: (os.makedirs(os.path.dirname(P + f), exist_ok=True), d.to_parquet(P + f, index=False, compression='zstd', compression_level=19))
    fc = pd.DataFrame(dict(age_cycle=b.cyc.astype('int32'), part=np.where((c not in CHG) & (b.V_off.notna()), 'pulsed', 'constant current'), Q_Ah=(b.b * .5 + .25).astype('float32'), t_s=(b.t0 - t0).astype('float32'),
                           I_A=b.I.astype('float32'), V_mean=b.V.astype('float32'), V_max=b.V_max.astype('float32'), V_min=b.V_min.astype('float32'), T_cell=b['T'].astype('float32'), records=b.n.astype('int32')))
    # charge in the bins counts from the start of the fast charge as recorded (0.5 Ah steps of the counter)
    pq(fc.sort_values(['age_cycle', 't_s', 'Q_Ah'], kind='stable'), f'fast_charge_curves/{c}.parquet')
    r = load(work, c, 'raw'); r = r.sort_values(['cyc', 't'], kind='stable'); f = r.groupby(['cyc', 't']).cumcount().values; r['time'] = pd.to_datetime(r.t, unit='s') + pd.to_timedelta(np.minimum(f, 9) * 100, unit='ms')
    z = pd.DataFrame(dict(age_cycle=r.cyc.astype('int32'), time=r.time, type=r.type.astype('category'), I=r.I.astype('float32'), V=r.V.astype('float32'), Q=(r.Q - r.groupby(['cyc', 'step']).Q.transform('first')).astype('float32'), T_cell=r['T'].astype('float32')))
    ic = is_fast(r)
    pq(z[ic], f'fast_charge_0p1s/{c}.parquet'); full = r.cyc.values % 100 == 1; pq(z[full], f'full_cycles_0p1s/{c}.parquet')
    bad = a[a.fault != ''].age_cycle
    st = pd.DataFrame(dict(age_cycle=s.cycle, segment=s.kind.where(s.kind != 'drive cycle', 'drive cycle (' + s.type.astype(str) + ')').astype('category'), type=s.type.astype('category'), records=s.n, I_mean=s.I_mean, I_min=s.I_min, I_max=s.I_max, V_start=s.V_start, V_end=s.V_end, V_min=s.V_min, V_max=s.V_max,
                           Q_charged=np.maximum(s.dQ, 0), Q_discharged=np.maximum(-s.dQ, 0), lost_s=s.lost_s, T_mean=s.T_mean, T_min=s.T_min, T_max=s.T_max, valid=s.fault == '', fault=s.fault.astype('category'), cycle_has_fault=s.cycle.isin(bad), start=ts(s.t_start), end=ts(s.t_end)))
    pq(st, f'steps/{c}.parquet'); return s, a, miss


def tables(out, R):
    """Adds the group 1 rows to the tables of groups 2 and 3 (rows of the same cells are replaced)."""
    P = out.rstrip('/') + '/'; cells = list(R); key = lambda c: int(c[1:]); rd = lambda f: pd.read_csv(P + f)
    a = rd('ageing_cycles.csv'); a = a[~a.cell.isin(cells)]; z = rd('cells.csv'); z = z[~z.cell.isin(cells)]; l = rd('removed_faulty_records.csv'); l = l[~l.cell.isin(cells)]; new, zc, lg = [], [], []
    for c, (s, x, miss) in R.items():
        bad = x.fault != ''; tb = x.T_fault != ''
        y = pd.DataFrame(dict(cell=c, age_cycle=x.age_cycle, start=ts(x.start), Q_charged_Ah=x.Q_charged_Ah.round(4), Q_discharged_Ah=x.Q_discharged_Ah.round(4), T_max_degC=x.T_max_degC.round(1), fast_charge_minutes=x.fast_charge_minutes.round(4), fault=x.fault.where(bad), balance=x.balance.round(5),
                              Q_charged_clock_Ah=x.Q_charged_corr_Ah.round(4), Q_discharged_clock_Ah=x.Q_discharged_corr_Ah.round(4), T_fast_charge_degC=x.T_fast_charge_degC.round(2)))
        no_charge = x.fault.str.contains('step missing')
        y.loc[bad, ['Q_discharged_Ah', 'Q_discharged_clock_Ah', 'balance']] = np.nan; y.loc[no_charge, ['Q_charged_Ah', 'Q_charged_clock_Ah', 'fast_charge_minutes']] = np.nan
        jump = x.T_fault.str.startswith('temperature jump'); y.loc[jump, ['T_max_degC', 'T_fast_charge_degC']] = np.nan; new.append(y)
        for w, g in x[bad].groupby('fault'): lg.append((c, 'ageing_cycles.csv', 'Q_discharged_Ah, Q_discharged_clock_Ah, balance', g.age_cycle.min(), g.age_cycle.max(), len(g), w))
        if jump.any(): lg.append((c, 'ageing_cycles.csv', 'T_max_degC, T_fast_charge_degC', x.age_cycle[jump].min(), x.age_cycle[jump].max(), int(jump.sum()), 'temperature jump above 3 K within 1 s'))
        cc = c in CHG; zc.append(dict(cell=c, group=1, charging=CHG.get(c, PCC_TEXT), T_chamber_stated_degC=35, pulse_on_s=np.nan if cc else .5, pulse_off_s=np.nan if cc else .5, pulse_current_A=np.nan if cc else 200., first_day=str(ts(x.start.iloc[0]).date()), last_day=str(ts(x.end.iloc[-1]).date()),
                       reference_tests=0, reference_tests_with_removed_discharges=0, ageing_cycles=len(x), ageing_cycles_with_fault=int(bad.sum()), cycler_tests=np.nan, drive_cycle=DIS.get(c, 'WLTPBP'), Q_2C_first_Ah=round(x.Q_charged_corr_Ah.iloc[0], 2), Q_2C_last_Ah=round(x.Q_charged_corr_Ah.iloc[-1], 2)))
    z['drive_cycle'] = z.drive_cycle.fillna('WLTP') if 'drive_cycle' in z else 'WLTP'
    for d, f, n in ((a, 'ageing_cycles.csv', new), (z, 'cells.csv', [pd.DataFrame(zc)]), (l, 'removed_faulty_records.csv', [pd.DataFrame(lg, columns=l.columns)])):
        e = pd.concat([*n, d], ignore_index=True); e = e[[*d.columns, *[k for k in e.columns if k not in d.columns]]]; e['_k'] = e.cell.map(key); e = e.sort_values('_k', kind='stable').drop(columns='_k')
        for k in ('cycler_tests', 'reference_tests', 'ageing_cycles', 'values', 'group'):
            if k in e: e[k] = e[k].astype('Int64')
        if 'start' in e: e['start'] = pd.to_datetime(e.start).dt.strftime('%Y-%m-%d %H:%M:%S.%f').str[:-5]
        e.to_csv(P + f, index=False)


if __name__ == '__main__':
    work, out = sys.argv[1:3]; R = {}
    for c in sys.argv[3:]:
        R[c] = write(work, out, c); s, a, miss = R[c]; print(c, len(a), 'cycles, missing', miss, 'with fault', int((a.fault != '').sum()), 'temperature', int((a.T_fault != '').sum()))
    tables(out, R)
