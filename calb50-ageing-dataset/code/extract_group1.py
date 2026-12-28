#!/usr/bin/env python3
"""Group 1 of the CALB 50 Ah dataset (cells C3 to C9, 35 degC chamber): reads the blocks of ten ageing cycles
(<name>_(a-b).csv, one record per 0.1 s) and keeps
  steps     one row per cycler step of every cycle (times, current, voltage, charge, temperature, record checks),
  bins      the charge and the two 100 A discharge steps of every cycle on a 0.5 Ah grid,
  raw       every 0.1 s record of the fast charge of cycles 1, 51, 101, ... and of the whole cycle of 1, 101, 201, ...
Read only. usage: python extract_group1.py DATADIR WORKDIR --cells C4,C5 [--jobs 10]"""
import os, re, sys, glob, time, json, argparse
import numpy as np, pandas as pd
from multiprocessing import Pool
COL = ['Cycle Index', 'Step Index', 'Step Type', 'Current(A)', 'Voltage(V)', 'Charge(Ah)', 'Date', 'Temperature(C)']
BIN = 0.5


def blocks(data, cell):
    """All blocks of the longest export of a cell; of two blocks that start alike the longer one."""
    ex = {}
    for d in glob.glob(os.path.join(data, cell + '_*')):
        if not os.path.isdir(d): continue
        for f in os.listdir(d):
            m = re.match(r'^(%s_\w+?)_\((\d+)-(\d+)\)\.csv$' % cell, f)
            if m:
                k = ex.setdefault(m.group(1), {}); a, b = int(m.group(2)), int(m.group(3))
                if a not in k or b > k[a][0]: k[a] = (b, os.path.join(d, f))
    if not ex: return None, [], []
    name = max(ex, key=lambda n: max(b for b, _ in ex[n].values())); k = ex[name]; out = []; gaps = []; want = 1
    for a in sorted(k):
        if a > want: gaps.append((want, a - 1))
        out.append((a, k[a][0], k[a][1])); want = k[a][0] + 1
    return name, out, gaps


def date_s(s):
    u = s.unique(); t = pd.to_datetime(pd.Series(u).astype(str).str.replace(r'(\d\d)[.:](\d\d)[.:](\d\d)$', r'\1:\2:\3', regex=True), errors='coerce')
    v = (t - pd.Timestamp('1970-01-01')).dt.total_seconds().values
    return s.map(dict(zip(u, v))).values.astype(float)


def one(a):
    cell, lo, hi, f, work = a; t0 = time.time(); base = os.path.join(work, cell, '%05d' % lo)
    if os.path.exists(base + '_ok.json'): return json.load(open(base + '_ok.json'))
    try:
        d = pd.read_csv(f, usecols=COL)[COL]; d.columns = ['cyc', 'step', 'type', 'I', 'V', 'Q', 'date', 'T']
        for c in ('I', 'V', 'Q', 'T', 'cyc', 'step'): d[c] = pd.to_numeric(d[c], errors='coerce')
        n_all = len(d); bad = d[['cyc', 'step', 'I', 'V', 'Q']].isna().any(axis=1).values; d = d[~bad].reset_index(drop=True)
        d['t'] = date_s(d.date); d = d.drop(columns='date'); cyc = d.cyc.values; stp = d.step.values
        new = np.r_[True, (cyc[1:] != cyc[:-1]) | (stp[1:] != stp[:-1])]; run = np.cumsum(new) - 1; first = np.flatnonzero(new); last = np.r_[first[1:] - 1, len(d) - 1]
        dt = np.r_[0, np.diff(d.t.values)]; dt[new] = 0
        g = d.groupby(run, sort=True); q = d.Q.values; dq = np.r_[0, np.diff(q)]
        s = pd.DataFrame(dict(cycle=cyc[first].astype(int), step=stp[first].astype(int), type=d.type.values[first], n=last - first + 1, t_start=d.t.values[first], t_end=d.t.values[last],
                              I_mean=g.I.mean().values, I_abs=g.I.apply(lambda x: np.abs(x).mean()).values, I_min=g.I.min().values, I_max=g.I.max().values, frac_lowI=g.I.apply(lambda x: (np.abs(x) < 1).mean()).values,
                              V_start=d.V.values[first], V_end=d.V.values[last], V_min=g.V.min().values, V_max=g.V.max().values, Q_start=q[first], Q_end=q[last], Q_min=g.Q.min().values, Q_max=g.Q.max().values,
                              T_start=d['T'].values[first], T_end=d['T'].values[last], T_min=g['T'].min().values, T_max=g['T'].max().values, T_mean=g['T'].mean().values, T_missing=g['T'].apply(lambda x: x.isna().sum()).values,
                              T_jump=g['T'].apply(lambda x: np.nanmax(np.abs(np.diff(x.values[::10]))) if len(x) > 20 else 0.).values,
                              t_back=np.add.reduceat((dt < 0).astype(int), first), t_back_s=-np.minimum.reduceat(dt, first), gap_max_s=np.maximum.reduceat(dt, first), dQ_max=np.maximum.reduceat(np.where(new, 0, np.abs(dq)), first), block=lo))
        # rising pulses in the charge
        on = d.I.values > 150; s['n_pulse'] = np.add.reduceat((on & np.r_[True, ~on[:-1]]).astype(int), first)
        # 0.5 Ah grid: charge steps joined per cycle; CC discharge steps each for itself
        ty = d.type.astype(str); chg = ty.str.startswith('chg').values; dch = ty.str.startswith('dchg').values; d['run'] = run
        B = []
        for m, kind in ((chg, 'charge'), (dch, 'discharge')):
            x = d[m].copy()
            if not len(x): continue
            key = ['cyc'] if kind == 'charge' else ['cyc', 'step']
            q0 = x.groupby(key, sort=False).Q.transform('first'); x['b'] = np.floor(np.abs(x.Q - q0) / BIN + 1e-6).astype(int); x['on'] = np.abs(x.I) > 1; x['Von'] = x.V.where(x.on); x['Voff'] = x.V.where(~x.on)
            y = x.groupby(['cyc', 'step', 'b'], sort=False).agg(n=('V', 'size'), t0=('t', 'min'), t1=('t', 'max'), I=('I', 'mean'), V=('V', 'mean'), V_max=('V', 'max'), V_min=('V', 'min'), V_on=('Von', 'mean'), V_off=('Voff', 'mean'), T=('T', 'mean')).reset_index(); y['kind'] = kind; B.append(y)
        bins = pd.concat(B, ignore_index=True) if B else pd.DataFrame()
        keep = np.isin(cyc % 50, [1]) & chg | np.isin(cyc % 100, [1])
        raw = d.loc[keep, ['cyc', 'step', 'type', 't', 'I', 'V', 'Q', 'T']]
        s.to_pickle(base + '_steps.pkl'); bins.to_pickle(base + '_bins.pkl')
        if len(raw): raw.to_pickle(base + '_raw.pkl')
        r = dict(cell=cell, lo=lo, hi=hi, file=os.path.basename(f), bytes=os.path.getsize(f), records=int(n_all), dropped=int(bad.sum()), cycles=int(s.cycle.nunique()), cmin=int(s.cycle.min()), cmax=int(s.cycle.max()), seconds=round(time.time() - t0, 1))
        json.dump(r, open(base + '_ok.json', 'w')); return r
    except Exception as e:
        return dict(cell=cell, lo=lo, hi=hi, file=os.path.basename(f), error=repr(e)[:300])


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('data'); p.add_argument('work'); p.add_argument('--cells', required=True); p.add_argument('--jobs', type=int, default=10); p.add_argument('--limit', type=int, default=0); a = p.parse_args()
    J = []; os.makedirs(a.work, exist_ok=True); log = open(os.path.join(a.work, 'extract_log.txt'), 'a', buffering=1)
    def say(x): print(x, flush=True); log.write(time.strftime('%Y-%m-%d %H:%M:%S ') + x + '\n')
    for c in a.cells.split(','):
        n, b, g = blocks(a.data, c); os.makedirs(os.path.join(a.work, c), exist_ok=True)
        say('%s export %s: %d blocks, cycles %s to %s, gaps %s' % (c, n, len(b), b[0][0] if b else '-', b[-1][1] if b else '-', g))
        J += [(c, lo, hi, f, a.work) for lo, hi, f in (b[:a.limit] if a.limit else b)]
    t0 = time.time(); R = []
    with Pool(a.jobs) as P:
        for i, r in enumerate(P.imap_unordered(one, J)):
            R.append(r)
            if 'error' in r: say('ERROR %s' % r)
            if (i + 1) % 25 == 0: say('%d of %d blocks, %.0f s' % (i + 1, len(J), time.time() - t0))
    for c in a.cells.split(','):
        for k in ('steps', 'bins', 'raw'):
            f = sorted(glob.glob(os.path.join(a.work, c, '*_%s.pkl' % k)))
            if f:
                x = pd.concat([pd.read_pickle(i) for i in f], ignore_index=True)
                o = {}
                for v in x.columns:
                    y = x[v]
                    if y.dtype.kind == 'f': o[v] = y.values if v in ('t', 't0', 't1', 't_start', 't_end') else y.values.astype(np.float32)
                    elif y.dtype.kind in 'iub': o[v] = y.values.astype(np.int32)
                    else: o[v] = y.astype(str).values.astype('U12')
                np.savez_compressed(os.path.join(a.work, '%s_%s.npz' % (c, k)), **o)
                say('%s %s: %d rows' % (c, k, len(x)))
    pd.DataFrame(R).sort_values(['cell', 'lo']).to_csv(os.path.join(a.work, 'blocks_%s.csv' % a.cells.replace(',', '_')), index=False)
    e = [r for r in R if 'error' in r]; say('DONE: %d blocks, %d errors, %.0f s' % (len(R), len(e), time.time() - t0)); sys.exit(1 if e else 0)
