#!/usr/bin/env python3
"""Build the clean CALB 50 Ah ageing dataset from the raw Neware exports.

Stage 1 (extract): stream every record and temperature sheet from the zip (read only), keep
  - reference tests at 1 s, their short steps (pulses, rests up to 3 min) at the full 0.1 s,
  - the first 3 h of ageing after each reference test at the full 0.1 s,
  - one summary row for every step of every test (all ageing cycles included).
Stage 2 (assemble): fault detection, removal, flags and the files of the dataset.

usage: python build_dataset.py extract ZIP WORKDIR [--jobs 4] [--only TEST]
       python build_dataset.py assemble WORKDIR OUTDIR
"""
import io, os, re, sys, time, json, zipfile, threading, subprocess, argparse
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ZH = {'恒流放电': 'CC DChg', '恒流充电': 'CC Chg', '恒流恒压充电': 'CCCV Chg', '搁置': 'Rest', '脉冲': 'Pulse',
      '模拟工况': 'SIM', '恒压充电': 'CV Chg', '循环': 'Cycle', '结束': 'End'}
CELLS = ['C%d' % k for k in range(17, 33)]
FC_TYPES = ['CC Chg', 'Pulse']   # step types of the fast charge of an ageing cycle
FC_BIN_AH = 0.5                  # charge grid of the fast-charge curves
EXCLUDE = {'C17_CC_WLTP/round 3/250151-1-1-28-DESKTOP-VUG5DMJ.xlsx'}  # second export of test 250151-1-1-28
NCOL_REC, NCOL_AUX = 15, 5
_si = re.compile(r'<si>(.*?)</si>', re.S); _t = re.compile(r'<t[^>]*>(.*?)</t>', re.S)


def shared_strings(x):
    if 'xl/sharedStrings.xml' not in x.namelist():
        return []
    raw = x.read('xl/sharedStrings.xml').decode('utf-8', 'replace')
    return [''.join(_t.findall(m)) for m in _si.findall(raw)]


def sheet_map(x):
    wb = x.read('xl/workbook.xml').decode('utf-8'); rel = x.read('xl/_rels/workbook.xml.rels').decode('utf-8')
    rid = {}
    for m in re.finditer(r'<Relationship\s([^>]*?)/?>', rel):
        i = re.search(r'\bId="([^"]+)"', m.group(1)); tg = re.search(r'\bTarget="([^"]+)"', m.group(1))
        if i and tg:
            rid[i.group(1)] = tg.group(1)
    out = {}
    for m in re.finditer(r'<sheet\s([^>]*?)/?>', wb):
        name = re.search(r'\bname="([^"]*)"', m.group(1)).group(1); r = re.search(r'r:id="([^"]*)"', m.group(1)).group(1)
        tg = rid[r].lstrip('/'); out[name] = tg if tg.startswith('xl/') else 'xl/' + tg
    return out


def read_sheet_small(x, part, ss):
    """Rows of a small sheet as lists of strings (for the test sheet with the step plan)."""
    raw = x.read(part).decode('utf-8', 'replace'); rows = []
    for r in re.findall(r'<row [^>]*>(.*?)</row>', raw, flags=re.S):
        d = {}
        for a, body in re.findall(r'<c ([^>]*?)(?:/>|>(.*?)</c>)', r, flags=re.S):
            ref = re.search(r'r="([A-Z]+)\d+"', a); v = re.findall(r'<v>(.*?)</v>', body or '')
            col = 0
            for ch in ref.group(1):
                col = col * 26 + ord(ch) - 64
            val = ss[int(v[0])] if ('t="s"' in a and v) else (''.join(_t.findall(body or '')) if 'inlineStr' in a else (v[0] if v else ''))
            d[col - 1] = val
        rows.append(d)
    return rows


def hms(s):
    try:
        p = str(s).split(':'); return int(p[0]) * 3600 + int(p[1]) * 60 + float(p[2])
    except Exception:
        return np.nan


def step_plan(x, sm, ss):
    """Planned steps: index -> (name, planned time in s, current in A); and the set of reference-test steps."""
    rows = read_sheet_small(x, sm['test'], ss)
    h = next(i for i, r in enumerate(rows) if any(str(v).strip() in ('Step Index', '工步号') for v in r.values()) and len(r) > 5)
    hdr = rows[h]; inv = {str(v).strip(): k for k, v in hdr.items()}
    ci = inv.get('Current(A)', inv.get('电流(A)')); ti = inv.get('Step Time(hh:mm:ss.ms)', inv.get('工步时间(hh:mm:ss.ms)')); ni = inv.get('Step Name', inv.get('工步名称'))
    plan = {}
    for r in rows[h + 1:]:
        try:
            k = int(r.get(min(r), ''))
        except Exception:
            continue
        name = ZH.get(r.get(ni, ''), r.get(ni, ''))
        try:
            cur = float(r.get(ci, '') or 'nan')
        except Exception:
            cur = np.nan
        plan[k] = (name, hms(r.get(ti, '')) if name not in ('Cycle',) else np.nan, cur)
    first_age = min([k for k, (n, t, c) in plan.items() if (c >= 99) or n in ('Pulse', 'SIM')] or [10 ** 6])
    rpt = {k for k in plan if k < first_age}
    meta = {}
    for r in rows[:h]:
        vals = [r[c] for c in sorted(r)]
        for a, b in zip(vals[0::2], vals[1::2]):
            meta[str(a).strip()] = b
    return plan, rpt, meta


def stream_sheet(x, part, ncol, binpath):
    """Run the C reader on one worksheet; returns an array (rows, ncol + 1)."""
    p = subprocess.Popen([binpath, str(ncol)], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    def feed():
        with x.open(part) as f:
            while True:
                b = f.read(1 << 23)
                if not b:
                    break
                p.stdin.write(b)
        p.stdin.close()
    th = threading.Thread(target=feed); th.start()
    out = p.stdout.read(); th.join(); p.wait()
    if p.returncode:
        raise RuntimeError('xlsxrows failed on %s' % part)
    return np.frombuffer(out, dtype=np.float64).reshape(-1, ncol + 1)


def date_seconds(ss):
    """Shared-string index -> seconds since 1970 for strings that are dates (NaN otherwise)."""
    s = pd.to_datetime(pd.Series(ss, dtype=object), format='%Y-%m-%d %H:%M:%S', errors='coerce')
    v = s.values.astype('datetime64[s]').astype('float64'); v[s.isna().values] = np.nan
    return v


def list_tests(zpath):
    Z = zipfile.ZipFile(zpath); tests = {}
    for i in Z.infolist():
        n = i.filename
        if i.is_dir() or not n.endswith('.xlsx') or n in EXCLUDE:
            continue
        top = n.split('/')[0]
        if top.startswith('Precondition'):
            tests[('pre' + re.findall(r'\d+', os.path.basename(n))[0], os.path.basename(n)[:-5], '')] = [(n, i.file_size)]
            continue
        cell = top.split('_')[0]
        if cell not in CELLS:
            continue
        base = re.sub(r'(_\d+)?\.xlsx$', '', os.path.basename(n)); folder = os.path.dirname(n)
        tests.setdefault((cell, base, folder), []).append((n, i.file_size))
    # a test stored in two folders: keep the copy with more data
    best = {}
    for (cell, base, folder), files in tests.items():
        size = sum(s for _, s in files)
        if (cell, base) not in best or size > best[(cell, base)][1]:
            best[(cell, base)] = (folder, size, files)
    out = []
    for (cell, base), (folder, size, files) in best.items():
        def order(fn):
            m = re.search(r'_(\d+)\.xlsx$', fn); return int(m.group(1)) if m else 0
        out.append(dict(cell=cell, test=base, folder=folder, size=size, files=sorted([f for f, _ in files], key=order)))
    dropped = [(c, b, f) for (c, b, f) in tests if best[(c, b)][0] != f]
    return out, dropped


def extract_test(zpath, T, work, binpath):
    t0 = time.time(); Z = zipfile.ZipFile(zpath)
    keep_parts, step_parts = [], []
    plan = rpt = None; meta = {}
    carry = None          # state across the files of one test
    bin_parts = []
    n_rec = n_aux = 0; mism = 0
    for fn in T['files']:
        x = zipfile.ZipFile(io.BytesIO(Z.read(fn))); sm = sheet_map(x); ss = shared_strings(x)
        if 'test' in sm and plan is None:
            plan, rpt, meta = step_plan(x, sm, ss)
        recpart = sm.get('record') or sm.get('记录') or 'xl/worksheets/sheet4.xml'
        auxpart = sm.get('auxTemp') or sm.get('辅助温度')  # some tests have no temperature sheet
        R = stream_sheet(x, recpart, NCOL_REC, binpath)
        A = stream_sheet(x, auxpart, NCOL_AUX, binpath) if auxpart else np.zeros((0, NCOL_AUX + 1))
        R = R[(R[:, 0] == 0) & np.isfinite(R[:, 1]) & np.isfinite(R[:, 2]) & np.isfinite(R[:, 14])]  # drop rows without cycle, step or date
        A = A[(A[:, 0] == 0) & np.isfinite(A[:, 1])]
        dsec = date_seconds(ss)
        cyc, stp = R[:, 1], R[:, 2]
        sarr = np.array([ZH.get(s, s) for s in ss] + [''], dtype=object)
        typ = sarr[np.where(np.isfinite(R[:, 3]), R[:, 3], len(ss)).astype(int)]
        I, V, Q, Qc, Qd = R[:, 6], R[:, 7], R[:, 8], R[:, 9], R[:, 10]
        ds = dsec[R[:, 14].astype(int)]
        # temperature: by position when the sheets have the same length, else by time
        hdr_aux = None
        T1 = np.full(len(R), np.nan); T2 = np.full(len(R), np.nan)
        if len(A):
            adate = dsec[A[:, 2].astype(int)]
            # second sensor: column D unless it is the temperature difference
            Araw = A
            two = 'T2' in ss or 't1' in ss
            if len(A) == len(R):
                T1 = A[:, 3]; T2 = A[:, 4] if two else T2
            else:
                mism += 1
                o = np.argsort(adate, kind='stable')
                T1 = np.interp(ds, adate[o], A[o, 3]); T2 = np.interp(ds, adate[o], A[o, 4]) if two else T2
        n_rec += len(R); n_aux += len(A)
        # time with 0.1 s: index within each second
        newsec = np.r_[True, ds[1:] != ds[:-1]]
        gstart = np.maximum.accumulate(np.where(newsec, np.arange(len(ds)), 0))
        t = ds + 0.1 * (np.arange(len(ds)) - gstart)
        # runs of one step
        key_change = np.r_[True, (cyc[1:] != cyc[:-1]) | (stp[1:] != stp[:-1])]
        if carry is not None and len(R) and cyc[0] == carry['cyc'] and stp[0] == carry['stp']:
            key_change[0] = False
        run = np.cumsum(key_change) + (carry['run'] if carry is not None else 0) - (0 if key_change[0] else (0 if carry is None else 0))
        if carry is not None and not key_change[0]:
            run = run + 0  # first run continues the last run of the previous file
        if carry is not None and key_change[0]:
            pass
        # step stats per run
        u, first = np.unique(run, return_index=True)
        last = np.r_[first[1:] - 1, len(run) - 1]
        def red(fn_, a):
            return np.array([fn_(a[s:e + 1]) for s, e in zip(first, last)])
        aI = np.abs(I)
        cnt = last - first + 1
        sums = np.add.reduceat(I, first); low = np.add.reduceat((aI < 1.0).astype(np.int64), first)
        rise = (I > 20) & np.r_[False, I[:-1] <= 20] & ~key_change   # starts of current pulses within a step
        nrise = np.add.reduceat(rise.astype(np.int64), first)
        stats = pd.DataFrame(dict(run=u, cyc=cyc[first], step=stp[first], type=typ[first], n=cnt, t_start=t[first], t_end=t[last],
                                  I_sum=sums, I_min=np.minimum.reduceat(I, first), I_max=np.maximum.reduceat(I, first), n_lowI=low,
                                  V_start=V[first], V_end=V[last], V_min=np.minimum.reduceat(V, first), V_max=np.maximum.reduceat(V, first),
                                  Q_end=Q[last], Qc_end=Qc[last], Qd_end=Qd[last],
                                  T_max=np.fmax.reduceat(T1, first), T_min=np.fmin.reduceat(T1, first), T_sum=np.add.reduceat(np.nan_to_num(T1), first),
                                  T2_max=np.fmax.reduceat(T2, first), n_rise=nrise, file=os.path.basename(fn)))
        step_parts.append(stats)
        # fast charge of the ageing cycles on a charge grid (step-local charge of the cycler)
        in_rpt0 = np.isin(stp, list(rpt)) if rpt else np.zeros(len(stp), bool)
        fc = (~in_rpt0) & np.isin(typ, FC_TYPES) & (not T['cell'].startswith('pre'))
        if fc.any():
            fb = pd.DataFrame(dict(run=run[fc], b=np.floor(np.abs(Qc[fc]) / FC_BIN_AH).astype(np.int32), t=t[fc], I=I[fc], V=V[fc], T=T1[fc]))
            fb['Tn'] = np.isfinite(fb['T']).astype(np.int32); fb['T'] = fb['T'].fillna(0.0)
            g0 = fb.groupby(['run', 'b'], sort=False)
            bin_parts.append(pd.DataFrame(dict(n=g0.t.size(), t0=g0.t.min(), t1=g0.t.max(), I_sum=g0.I.sum(), V_sum=g0.V.sum(), V_max=g0.V.max(), V_min=g0.V.min(), T_sum=g0['T'].sum(), T_n=g0.Tn.sum())).reset_index())
        # rows to keep
        in_rpt = np.isin(stp, list(rpt)) if rpt else np.ones(len(stp), bool)
        if T['cell'].startswith('pre'):
            in_rpt[:] = True
        short = np.isin(stp, [k for k, (n, tt, c) in (plan or {}).items() if np.isfinite(tt) and tt <= 180 and n != 'Cycle'])
        first_of_run = key_change; last_of_run = np.r_[key_change[1:], True]
        keep_rpt = in_rpt & (short | newsec | first_of_run | last_of_run)
        # first 3 h of ageing after each reference test
        age = ~in_rpt
        trans = np.r_[True, age[1:] != age[:-1]]
        stretch_start = np.maximum.accumulate(np.where(trans, np.arange(len(age)), 0))
        t_start = t[stretch_start]
        if carry is not None and len(age) and age[0] and carry['age']:
            same = stretch_start == 0
            t_start = np.where(same, carry['age_start'], t_start)
        keep_age = age & (t - t_start <= 3 * 3600)
        keep = keep_rpt | keep_age
        part = pd.DataFrame(dict(cyc=cyc[keep].astype(np.int32), step=stp[keep].astype(np.int16), type=typ[keep], t=t[keep], I=I[keep].astype(np.float32),
                                 V=V[keep].astype(np.float32), Q=Q[keep].astype(np.float32), Qchg=Qc[keep].astype(np.float32), Qdis=Qd[keep].astype(np.float32),
                                 T1=T1[keep].astype(np.float32), T2=T2[keep].astype(np.float32), full_rate=(short | keep_age)[keep], rpt=in_rpt[keep]))
        keep_parts.append(part)
        carry = dict(cyc=cyc[-1], stp=stp[-1], run=run[-1], age=bool(age[-1]), age_start=float(t_start[-1]) if len(t_start) else np.nan)
        del R, A, x
    rec = pd.concat(keep_parts, ignore_index=True); st = pd.concat(step_parts, ignore_index=True)
    # merge runs that continue across file boundaries
    g = st.groupby('run', sort=True)
    st = pd.DataFrame(dict(cyc=g.cyc.first(), step=g.step.first(), type=g.type.first(), n=g.n.sum(), t_start=g.t_start.min(), t_end=g.t_end.max(),
                           I_mean=g.I_sum.sum() / g.n.sum(), I_min=g.I_min.min(), I_max=g.I_max.max(), frac_lowI=g.n_lowI.sum() / g.n.sum(),
                           V_start=g.V_start.first(), V_end=g.V_end.last(), V_min=g.V_min.min(), V_max=g.V_max.max(),
                           Q_end=g.Q_end.last(), Qc_end=g.Qc_end.last(), Qd_end=g.Qd_end.last(), T_max=g.T_max.max(), T_min=g.T_min.min(),
                           T_mean=g.T_sum.sum() / g.n.sum(), T2_max=g.T2_max.max(), n_rise=g.n_rise.sum(), file=g.file.first())).reset_index()
    st['plan_I'] = st.step.map(lambda k: (plan or {}).get(int(k), (None, None, np.nan))[2])
    st['plan_time'] = st.step.map(lambda k: (plan or {}).get(int(k), (None, np.nan, None))[1])
    st['rpt_step'] = st.step.isin(list(rpt)) if rpt else True
    out = os.path.join(work, T['cell']); os.makedirs(out, exist_ok=True)
    rec.to_parquet(os.path.join(out, T['test'] + '_records.parquet'), compression='zstd', index=False)
    st.to_parquet(os.path.join(out, T['test'] + '_steps.parquet'), compression='zstd', index=False)
    if bin_parts:
        B = pd.concat(bin_parts, ignore_index=True); gb = B.groupby(['run', 'b'])
        B = pd.DataFrame(dict(n=gb.n.sum(), t0=gb.t0.min(), t1=gb.t1.max(), I_sum=gb.I_sum.sum(), V_sum=gb.V_sum.sum(), V_max=gb.V_max.max(), V_min=gb.V_min.min(), T_sum=gb.T_sum.sum(), T_n=gb.T_n.sum())).reset_index()
        B.to_parquet(os.path.join(out, T['test'] + '_fcbins.parquet'), compression='zstd', index=False)
    info = dict(cell=T['cell'], test=T['test'], folder=T['folder'], files=len(T['files']), records=int(n_rec), aux=int(n_aux), aux_mismatch_files=mism,
                kept=len(rec), steps=len(st), seconds=round(time.time() - t0, 1), meta=meta,
                plan={int(k): [v[0], (None if not np.isfinite(v[1]) else v[1]), (None if not np.isfinite(v[2]) else v[2])] for k, v in (plan or {}).items()}, rpt_steps=sorted(int(k) for k in (rpt or [])))
    json.dump(info, open(os.path.join(out, T['test'] + '_info.json'), 'w'), ensure_ascii=False, indent=1, default=str)
    return info


# ----------------------------------------------------------------------------------------------
# Stage 2: assemble
G2 = {'C17': 'constant current 100 A', 'C18': 'constant current 100 A', 'C19': 'pulsed 200 A, 1 Hz, 50 % duty', 'C20': 'pulsed 200 A, 1 Hz, 50 % duty',
      'C21': 'pulsed 200 A, 0.1 Hz, 50 % duty', 'C22': 'pulsed 200 A, 0.1 Hz, 50 % duty', 'C23': 'pulsed 200 A, 5 Hz, 50 % duty', 'C24': 'pulsed 200 A, 5 Hz, 50 % duty'}
# Group 3 as measured from the records (26 Dec); the test summary gives 0.2 Hz for C27/C28 and 2 Hz for C31/C32
G3 = {'C25': 'pulsed 125 A, 8 s on 2 s off (0.1 Hz)', 'C26': 'pulsed 125 A, 8 s on 2 s off (0.1 Hz)', 'C27': 'pulsed 125 A, 0.4 s on 0.1 s off (2 Hz)', 'C28': 'pulsed 125 A, 0.4 s on 0.1 s off (2 Hz)',
      'C29': 'pulsed 125 A, 0.8 s on 0.2 s off (1 Hz)', 'C30': 'pulsed 125 A, 0.8 s on 0.2 s off (1 Hz)', 'C31': 'pulsed 111 A, 9 s on 1 s off (0.1 Hz)', 'C32': 'pulsed 111 A, 9 s on 1 s off (0.1 Hz)'}
CHARGING = {**G2, **G3}
SETPOINT = {**{c: 20 for c in G2}, **{c: 25 for c in G3}}
GROUP = {**{c: 2 for c in G2}, **{c: 3 for c in G3}}
DISCHARGE_TYPES = ('CC DChg', 'SIM')
# Files whose rows are out of time order (rows of later dates mixed in; found on 26 Dec by comparing each record's date
# with the rolling median of 2,001 neighbouring records: more than 1 h away in 100 or more rows). Their records and steps
# are excluded. All other files of the dataset have no such rows (checked by the step counts of each test).
DAMAGED_FILES = {'250151-1-4-29': ['250151-1-4-29.xlsx'] + ['250151-1-4-29_%d.xlsx' % k for k in range(20, 28)]}
CLEAN_WINDOW = {'250151-1-4-29': ('2023-12-16 16:13:09', '2024-01-08 17:33:52')}



def load_cell(work, cell):
    import glob
    infos = sorted((json.load(open(p)) for p in glob.glob(os.path.join(work, cell, '*_info.json'))), key=lambda i: i['test'])
    S, R, BINS = [], [], []
    for i in infos:
        s = pd.read_parquet(os.path.join(work, cell, i['test'] + '_steps.parquet')); s['test'] = i['test']
        r = pd.read_parquet(os.path.join(work, cell, i['test'] + '_records.parquet')); r['test'] = i['test']
        S.append(s); R.append(r)
        fb = os.path.join(work, cell, i['test'] + '_fcbins.parquet')
        if os.path.exists(fb):
            b = pd.read_parquet(fb); b['test'] = i['test']; BINS.append(b)
    S = pd.concat(S, ignore_index=True); R = pd.concat(R, ignore_index=True)
    dmg = S.test.map(lambda t: t in DAMAGED_FILES) & S.apply(lambda r: r.file in DAMAGED_FILES.get(r.test, []), axis=1)
    S = S[~dmg]
    for test, (a, b) in CLEAN_WINDOW.items():
        ta, tb = pd.Timestamp(a).timestamp(), pd.Timestamp(b).timestamp()
        R = R[(R.test != test) | ((R.t >= ta) & (R.t <= tb))]
    S = S.sort_values('t_start', kind='stable').reset_index(drop=True)
    R = R.sort_values('t', kind='stable').reset_index(drop=True)
    B = pd.concat(BINS, ignore_index=True) if BINS else None
    return infos, S, R, B


def label_steps(S):
    """Ageing cycle number, reference-test number and a segment name for every step."""
    S['seg_id'] = np.arange(len(S))
    # an ageing cycle starts with its fast charge (a pulse step, or a 100 A charge that does not follow a pulse step)
    chg = S.type.isin(['CC Chg', 'Pulse']).values
    prev_chg = np.r_[False, chg[:-1]]
    start = chg & ~prev_chg & ~S.rpt_step.values
    cnum = np.cumsum(start).astype(float)
    blk_id = np.cumsum(np.r_[True, S.rpt_step.values[1:] != S.rpt_step.values[:-1]])
    # steps of an ageing block before its first fast charge (the discharge to 2.8 V after a reference test) belong to no cycle
    first_start = pd.Series(np.where(start, np.arange(len(S)), np.nan)).groupby(blk_id).transform('min').values
    ac = np.where(~S.rpt_step.values & (np.arange(len(S)) >= np.nan_to_num(first_start, nan=1e18)), cnum, np.nan)
    S['age_cycle'] = ac
    blk = (S.rpt_step != S.rpt_step.shift()).cumsum()
    S['rpt'] = np.nan
    r = S[S.rpt_step]
    ids = {b: k + 1 for k, b in enumerate(r.groupby(blk[S.rpt_step]).size().index)}
    S.loc[S.rpt_step, 'rpt'] = blk[S.rpt_step].map(ids).values
    S['cycles_before'] = np.maximum.accumulate(np.nan_to_num(S.age_cycle.values, nan=0)).astype(int)
    # segment names inside a reference test
    seg = np.full(len(S), '', object)
    I = S.plan_I.values; ty = S.type.values; Vs = S.V_start.values; Ve = S.V_end.values; pt = S.plan_time.values
    for k in range(len(S)):
        if not S.rpt_step.iat[k]:
            seg[k] = {'CC Chg': 'fast charge', 'Pulse': 'fast charge (pulsed)', 'SIM': 'drive cycle (WLTP)', 'CC DChg': 'discharge 100 A', 'Rest': 'rest'}.get(ty[k], ty[k])
            continue
        if ty[k] == 'Rest':
            seg[k] = 'rest %d s' % pt[k] if np.isfinite(pt[k]) else 'rest'
        elif ty[k] == 'CC DChg' and np.isfinite(pt[k]) and pt[k] <= 30:
            seg[k] = 'pulse discharge %g A %g s' % (I[k], pt[k])
        elif ty[k] == 'CC Chg' and np.isfinite(pt[k]) and pt[k] <= 30:
            seg[k] = 'pulse charge %g A %g s' % (I[k], pt[k])
        elif ty[k] == 'CC DChg' and Ve[k] < 2.9 and Vs[k] > 4.2:
            seg[k] = 'full discharge %g A' % I[k]
        elif ty[k] == 'CC DChg' and Ve[k] < 2.9:
            seg[k] = 'discharge to 2.8 V %g A' % I[k]
        elif ty[k] == 'CC DChg':
            seg[k] = 'discharge to next SOC %g A' % I[k]
        elif ty[k] == 'CCCV Chg' and Vs[k] < 3.3:
            seg[k] = 'full charge CCCV %g A' % I[k]
        elif ty[k] in ('CCCV Chg', 'CC Chg'):
            seg[k] = 'charge %g A' % I[k]
        else:
            seg[k] = ty[k]
    S['segment'] = seg
    return S


def detect_faults(S, cell):
    """Rule 1 (current missing), rule 2 (0.5C discharge current wrong), rule 3 (ageing-cycle charge balance)."""
    S['fault'] = ''
    disc = S.type.isin(DISCHARGE_TYPES).values
    # steps of 60 s or longer: more than half of the records below 1 A; shorter steps (pulses): more than 90 %
    # (a drive cycle idles about 16 % of the time, and its last short step at 2.8 V can idle more)
    long_ = S.n.values >= 600
    r1 = disc & (((S.frac_lowI.values > 0.5) & long_) | (S.frac_lowI.values > 0.9)) & ((S.V_start - S.V_end).values > 0.05)
    S.loc[r1, 'fault'] = 'current missing (recorded current below 1 A while the voltage falls)'
    # rule 2: full 0.5C discharges in reference tests, charge balance with the full charge before
    S['I_implied'] = np.nan
    fd = S.index[S.segment.str.startswith('full discharge 25')]
    for k in fd:
        # the full charge from empty that follows this discharge (else the one before it)
        nxt = S.loc[k + 1:k + 1]
        prev = nxt[(nxt.segment.str.startswith('full charge CCCV')) & (nxt.rpt == S.at[k, 'rpt'])]
        if not len(prev):
            prev = S.loc[k - 1:k - 1]
            prev = prev[(prev.segment.str.startswith('full charge CCCV')) & (prev.rpt == S.at[k, 'rpt'])]
        if len(prev):
            dur = (S.at[k, 't_end'] - S.at[k, 't_start']) / 3600
            S.at[k, 'I_implied'] = prev.Qc_end.iloc[-1] / dur if dur > 0 else np.nan
            if abs(S.at[k, 'I_implied'] - 25) > 1 and not S.at[k, 'fault']:
                S.at[k, 'fault'] = 'current wrong (charge balance gives %.1f A instead of 25 A)' % S.at[k, 'I_implied']
    return S


def apply_removal(S):
    """Remove faulty steps; in a reference test with any faulty step, keep only full charges from empty and their rests."""
    S['valid'] = S.fault == ''
    S['remove_reason'] = np.where(S.fault != '', S.fault, '')
    bad_rpt = set(S.loc[(S.fault != '') & S.rpt_step, 'rpt'].dropna())
    for r in bad_rpt:
        m = (S.rpt == r) & S.valid
        idx = S.index[m]
        keep = set()
        for k in idx:
            if S.at[k, 'segment'].startswith('full charge CCCV'):
                keep.add(k)
                if k + 1 in S.index and S.at[k + 1, 'type'] == 'Rest' and S.at[k + 1, 'rpt'] == r:
                    keep.add(k + 1)
        drop = [k for k in idx if k not in keep]
        S.loc[drop, 'valid'] = False
        S.loc[drop, 'remove_reason'] = 'reference test with a faulty discharge: state of charge of this step unknown'
    # rule 3 (added on 26 Dec after the first run): an ageing cycle goes from 2.8 V to 4.3 V and back, so the recorded
    # discharge must balance the recorded charge; outside 0.97 to 1.03 its discharge steps are faulty
    a = S[S.age_cycle.notna()]
    bal = a.groupby('age_cycle').Qd_end.sum() / a.groupby('age_cycle').Qc_end.sum()
    S['cycle_balance'] = S.age_cycle.map(bal)
    # the first cycle after a reference test starts from another state of charge: not judged
    blk = (S.rpt_step != S.rpt_step.shift()).cumsum()
    first_cycles = set(S[S.age_cycle.notna()].groupby(blk[S.age_cycle.notna()]).age_cycle.min())
    # changed on 26 Dec (second assembly): fixed reference 1.000, because the cell median of cycles 1 to 300 hides
    # faults present from the first cycle (e.g. C27 1.516, C31 0.656); clean cells have 1.000 to 1.003
    ref = 1.0
    S['balance_reference'] = ref
    judged = S.age_cycle.notna() & ~S.age_cycle.isin(list(first_cycles)) & np.isfinite(S.cycle_balance)
    r3 = judged & S.type.isin(DISCHARGE_TYPES) & ((S.cycle_balance - ref).abs() > 0.03) & (S.fault == '')
    S.loc[r3, 'fault'] = 'charge balance of the ageing cycle (discharge / charge) outside 0.97 to 1.03'
    S.loc[r3, 'valid'] = False; S.loc[r3, 'remove_reason'] = S.loc[r3, 'fault']
    # ageing cycles: a cycle with a faulty discharge is flagged as a whole (its charge steps stay valid)
    badc = set(S.loc[(S.fault != '') & ~S.rpt_step, 'age_cycle'].dropna())
    S['cycle_has_fault'] = S.age_cycle.isin(badc)
    return S


def _f32(df, cols):
    for c in cols:
        df[c] = df[c].astype(np.float32)
    return df


def fast_charge_curves(S, B):
    """Fast charge of every ageing cycle on the charge grid: one row per 0.5 Ah of charge."""
    st = S[S.age_cycle.notna() & ~S.rpt_step & S.type.isin(FC_TYPES)][['test', 'run', 'age_cycle', 'type', 't_start', 'Qc_end']]
    st = st.sort_values('t_start').copy()
    st['Q_offset'] = st.groupby('age_cycle').Qc_end.cumsum() - st.Qc_end
    st['t_charge_start'] = st.groupby('age_cycle').t_start.transform('min')
    m = B.merge(st, on=['test', 'run'], how='inner')
    out = pd.DataFrame(dict(age_cycle=m.age_cycle.astype(np.int32), part=np.where(m.type == 'Pulse', 'pulsed', 'constant current'),
                            Q_Ah=m.Q_offset + (m.b + 0.5) * FC_BIN_AH, t_s=m.t0 - m.t_charge_start, I_A=m.I_sum / m.n,
                            V_mean=m.V_sum / m.n, V_max=m.V_max, V_min=m.V_min, T_cell=np.where(m.T_n > 0, m.T_sum / m.T_n.clip(lower=1), np.nan),
                            records=m.n.astype(np.int32)))
    out = _f32(out, ['Q_Ah', 't_s', 'I_A', 'V_mean', 'V_max', 'V_min', 'T_cell'])
    return out.sort_values(['age_cycle', 't_s']).reset_index(drop=True)


def removed_periods(cell, st):
    rem = st[~st.valid & (st.remove_reason != '')].sort_values('start')
    rem = rem.assign(remove_reason=rem.remove_reason.str.replace(r'\(charge balance gives [\d.]+ A instead of 25 A\)', '(0.5C discharge: charge balance not 25 +/- 1 A)', regex=True))
    rows = []
    for reason, g in rem.groupby('remove_reason'):
        new = np.r_[True, (g.start.values[1:] - g.end.values[:-1]) > np.timedelta64(3, 'D')]
        for _, p in g.groupby(np.cumsum(new)):
            rows.append(dict(cell=cell, reason=reason, start=p.start.min(), end=p.end.max(), steps=len(p),
                             ageing_cycle_first=p.age_cycle.min(), ageing_cycle_last=p.age_cycle.max(),
                             reference_tests=' '.join(str(int(x)) for x in sorted(p.rpt.dropna().unique()))))
    return rows


def flag_charges(RT):
    """Rule 4 (26 Dec, after C27): in a reference test with a faulty discharge, the full 0.5C charge is suspect when it
    exceeds the last clean test of the cell by more than 1 Ah (a capacity cannot grow that much while the cell ages).
    Cells with no clean reference test at all cannot be checked (column no_clean_test_before)."""
    out = []
    for c, g in RT.groupby('cell', sort=False):
        last = np.nan; seen = False
        for i, r in g.sort_values('rpt').iterrows():
            if not r.discharge_fault and np.isfinite(r.Q_charge_0p5C_Ah):
                last = r.Q_charge_0p5C_Ah; seen = True; out.append((i, False, False))
            else:
                out.append((i, bool(np.isfinite(last) and r.Q_charge_0p5C_Ah > last + 1.0), not seen))
    f = pd.DataFrame(out, columns=['i', 'charge_suspect', 'no_clean_test_before']).set_index('i')
    return RT.join(f)


def assemble(work, outdir):
    import glob
    for d in ['reference_tests', 'fast_charge_curves', 'fast_charge_0p1s', 'steps', 'precondition']:
        os.makedirs(os.path.join(outdir, d), exist_ok=True)
    allrpt, removed, allcyc, cells = [], [], [], []
    for cell in CELLS:
        if not os.path.isdir(os.path.join(work, cell)):
            continue
        infos, S, R, B = load_cell(work, cell)
        S = label_steps(S); S = detect_faults(S, cell); S = apply_removal(S)
        edges = S.t_start.values
        k = np.clip(np.searchsorted(edges, R.t.values + 1e-6, side='right') - 1, 0, len(S) - 1)
        # a record belongs to the step with its own test, cycle and step index (time alone fails where two steps share a second)
        if not S.duplicated(['test', 'cyc', 'step']).any():
            key = pd.MultiIndex.from_frame(S[['test', 'cyc', 'step']])
            kk = key.get_indexer(pd.MultiIndex.from_frame(R[['test', 'cyc', 'step']].astype({'cyc': S.cyc.dtype, 'step': S.step.dtype})))
            k = np.where(kk >= 0, kk, k)
        else:
            print(cell, 'cycle/step indices not unique: records assigned by time', flush=True)
        for c in ['seg_id', 'rpt', 'age_cycle', 'cycles_before', 'segment', 'valid']:
            R[c] = S[c].values[k]
        el = R.t.values - S.t_start.values[k]
        last = np.r_[k[1:] != k[:-1], True]
        R['time'] = pd.to_datetime(R.t, unit='s')
        # reference tests: valid records; long rests thinned to 1 s for 60 s, then every 10 s
        rr = R[R.rpt.notna() & R.valid.astype(bool)]
        elr = el[rr.index.values]; lr = last[rr.index.values]
        longrest = (rr.type == 'Rest').values & ~rr.full_rate.values
        keep = ~longrest | (elr <= 60) | ((np.floor(elr).astype(np.int64) % 10) == 0) | lr
        rr = rr[keep]
        rr = rr[['test', 'rpt', 'cycles_before', 'seg_id', 'segment', 'time', 'type', 'I', 'V', 'Q', 'T1', 'T2', 'full_rate']].rename(columns={'T1': 'T_cell', 'T2': 'T_cell2', 'full_rate': 'at_0p1s'})
        rr['rpt'] = rr.rpt.astype(np.int16); rr['cycles_before'] = rr.cycles_before.astype(np.int32); rr['seg_id'] = rr.seg_id.astype(np.int32)
        for c in ['test', 'segment', 'type']:
            rr[c] = rr[c].astype('category')
        if rr.T_cell2.isna().all():
            rr = rr.drop(columns='T_cell2')
        rr.to_parquet(os.path.join(outdir, 'reference_tests', cell + '.parquet'), compression='zstd', compression_level=9, index=False)
        # 0.1 s records of the first fast charge after each reference test
        blk = np.cumsum(np.r_[True, S.rpt_step.values[1:] != S.rpt_step.values[:-1]])
        ag = S[~S.rpt_step & S.age_cycle.notna()]
        firsts = set(ag.groupby(blk[ag.index.values]).age_cycle.min())
        ff = R[R.rpt.isna() & R.type.isin(FC_TYPES) & R.age_cycle.isin(firsts) & R.full_rate]
        ff = ff[['age_cycle', 'cycles_before', 'time', 'type', 'I', 'V', 'Q', 'T1']].rename(columns={'T1': 'T_cell'})
        ff['age_cycle'] = ff.age_cycle.astype(np.int32); ff['cycles_before'] = ff.cycles_before.astype(np.int32); ff['type'] = ff.type.astype('category')
        ff.to_parquet(os.path.join(outdir, 'fast_charge_0p1s', cell + '.parquet'), compression='zstd', compression_level=9, index=False)
        # pulse shape, measured from the 0.1 s records of the first fast charges
        pon = poff = pI = np.nan
        pr = ff[ff.type == 'Pulse'].sort_values('time')
        if len(pr):
            on = pr.I.values > 20; tt = pr.time.values.astype('int64') / 1e9
            cut = np.flatnonzero((np.diff(on.astype(int)) != 0) | (np.diff(tt) > 60)) + 1   # split at pulse edges and between charges
            ron, roff = [], []
            for rgi in np.split(np.arange(len(on)), cut)[1:-1]:
                (ron if on[rgi[0]] else roff).append(tt[rgi[-1]] - tt[rgi[0]] + 0.1)
            pon, poff, pI = np.median(ron), np.median(roff), float(np.median(pr.I.values[on]))
        # fast charge of every ageing cycle
        fcc = fast_charge_curves(S, B)
        fcc.to_parquet(os.path.join(outdir, 'fast_charge_curves', cell + '.parquet'), compression='zstd', compression_level=9, index=False)
        # step table, every step of the history, with flags
        st = S[['test', 'seg_id', 'rpt', 'age_cycle', 'cycles_before', 'segment', 'type', 'plan_I', 'plan_time', 't_start', 't_end', 'n', 'I_mean', 'I_min', 'I_max', 'V_start', 'V_end', 'V_min', 'V_max', 'Qc_end', 'Qd_end', 'T_mean', 'T_min', 'T_max', 'I_implied', 'valid', 'fault', 'remove_reason', 'cycle_has_fault']].copy()
        st['start'] = pd.to_datetime(st.t_start, unit='s'); st['end'] = pd.to_datetime(st.t_end, unit='s')
        st = st.drop(columns=['t_start', 't_end']).rename(columns={'n': 'records', 'Qc_end': 'Q_charged', 'Qd_end': 'Q_discharged'})
        for c in ['test', 'segment', 'type', 'fault', 'remove_reason']:
            st[c] = st[c].astype('category')
        st.to_parquet(os.path.join(outdir, 'steps', cell + '.parquet'), compression='zstd', compression_level=9, index=False)
        removed += removed_periods(cell, st.assign(remove_reason=st.remove_reason.astype(str)))
        # one row per reference test
        rows = []
        for r, g in S[S.rpt.notna()].groupby('rpt'):
            fc = g[g.segment.str.startswith('full charge CCCV')]
            fd = g[g.segment.str.startswith('full discharge 25')]
            Trest = g[(g.type == 'Rest') & (g.plan_time >= 3000)].T_mean.median()
            faulty = bool((g.fault != '').any())
            if len(fc) == 0 and not g.segment.str.startswith('full discharge').any():
                continue   # no reference test was run, only its first rest
            rows.append(dict(cell=cell, rpt=int(r), start=pd.to_datetime(g.t_start.min(), unit='s'), ageing_cycles_before=int(g.cycles_before.iloc[0]),
                             Q_charge_0p5C_Ah=fc.Qc_end.mean(), n_full_charges=len(fc),
                             Q_discharge_0p5C_Ah=(fd[fd.valid].Qd_end.mean() if fd.valid.any() else np.nan),
                             I_implied_0p5C_discharge_A=(fd[fd.valid].I_implied.mean() if fd.valid.any() else np.nan), T_cell_rest_degC=Trest,
                             temperature_flag=bool(np.isfinite(Trest) and abs(Trest - SETPOINT[cell]) > 3), discharge_fault=faulty,
                             pulse_test_valid=bool(not faulty and g.segment.str.startswith('pulse').any())))
        allrpt += rows; RTc = pd.DataFrame(rows)
        # one row per ageing cycle
        a = S[S.age_cycle.notna()].groupby('age_cycle')
        isp = S.type == 'Pulse'
        cyc = pd.DataFrame(dict(start=pd.to_datetime(a.t_start.min(), unit='s'), Q_charged_Ah=a.Qc_end.sum(), Q_discharged_Ah=a.Qd_end.sum(), T_max_degC=a.T_max.max(),
                                fast_charge_minutes=a.apply(lambda g: ((g.t_end - g.t_start)[g.type.isin(FC_TYPES)]).sum() / 60),
                                fault=a.fault.apply(lambda f: '; '.join(sorted(set(x for x in f if x)))))).reset_index()
        cyc['age_cycle'] = cyc.age_cycle.astype(int)
        cyc['balance'] = cyc.Q_discharged_Ah / cyc.Q_charged_Ah
        cyc.insert(0, 'cell', cell); allcyc.append(cyc)
        chan = sorted({'-'.join(i['test'].split('-')[:3]) for i in infos})
        cells.append(dict(cell=cell, group=GROUP[cell], cycler_channel=' '.join(chan), charging=CHARGING[cell], T_chamber_stated_degC=SETPOINT[cell],
                          T_cell_rest_median_degC=RTc.T_cell_rest_degC.median(), pulse_on_s=pon, pulse_off_s=poff, pulse_current_A=pI,
                          first_day=S.t_start.min(), last_day=S.t_end.max(), reference_tests=len(RTc), reference_tests_with_removed_discharges=int(RTc.discharge_fault.sum()),
                          ageing_cycles=int(cyc.age_cycle.max()), ageing_cycles_with_fault=int((cyc.fault != '').sum()),
                          Q_0p5C_first_Ah=RTc.Q_charge_0p5C_Ah.iloc[0], Q_0p5C_last_Ah=RTc.Q_charge_0p5C_Ah.iloc[-1], cycler_tests=len(infos)))
        print(cell, 'steps', len(S), 'reference tests', len(RTc), 'faulty', int(RTc.discharge_fault.sum()), 'cycles', int(cyc.age_cycle.max()), 'fast-charge rows', len(fcc), flush=True)
    C0 = pd.DataFrame(cells)
    for c in ['first_day', 'last_day']:
        C0[c] = pd.to_datetime(C0[c], unit='s').dt.date
    C0.to_csv(os.path.join(outdir, 'cells.csv'), index=False, float_format='%.3f')
    RT = flag_charges(pd.DataFrame(allrpt)); RT.to_csv(os.path.join(outdir, 'reference_tests.csv'), index=False, float_format='%.4f')
    pd.DataFrame(removed, columns=['cell', 'reason', 'start', 'end', 'steps', 'ageing_cycle_first', 'ageing_cycle_last', 'reference_tests']).sort_values(['cell', 'start']).to_csv(os.path.join(outdir, 'removed_periods.csv'), index=False)
    C = pd.concat(allcyc); C.to_csv(os.path.join(outdir, 'ageing_cycles.csv'), index=False, float_format='%.4f')
    # precondition tests of the new cells (C17 to C24)
    P = []
    for d in sorted(glob.glob(os.path.join(work, 'pre*'))):
        for f in glob.glob(os.path.join(d, '*_records.parquet')):
            r = pd.read_parquet(f); r.insert(0, 'cell', 'C' + os.path.basename(d)[3:])
            P.append(r[['cell', 't', 'step', 'type', 'I', 'V', 'Q', 'T1']].rename(columns={'T1': 'T_cell', 'step': 'cycler_step'}))
    if P:
        P = pd.concat(P, ignore_index=True); P['time'] = pd.to_datetime(P.pop('t'), unit='s')
        for c in ['cell', 'type']:
            P[c] = P[c].astype('category')
        P.to_parquet(os.path.join(outdir, 'precondition', 'precondition_tests.parquet'), compression='zstd', compression_level=9, index=False)
    return C0, RT, C


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('stage'); ap.add_argument('a'); ap.add_argument('b'); ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--only', default=None); ap.add_argument('--bin', default=os.path.join(HERE, 'xlsxrows'))
    a = ap.parse_args()
    if a.stage == 'extract':
        tests, dropped = list_tests(a.a)
        os.makedirs(a.b, exist_ok=True)
        json.dump(dict(dropped_duplicates=dropped, excluded=sorted(EXCLUDE)), open(os.path.join(a.b, 'skipped.json'), 'w'), indent=1)
        if a.only:
            tests = [T for T in tests if T['test'] == a.only]
        tests.sort(key=lambda T: -T['size'])
        done = {os.path.basename(p)[:-10] for p in __import__('glob').glob(os.path.join(a.b, '*', '*_info.json'))}
        todo = [T for T in tests if T['test'] not in done]
        print('%d tests, %d to do, %.1f GB' % (len(tests), len(todo), sum(T['size'] for T in todo) / 1e9), flush=True)
        from concurrent.futures import ProcessPoolExecutor, as_completed
        t0 = time.time()
        with ProcessPoolExecutor(a.jobs) as ex:
            fut = {ex.submit(extract_test, a.a, T, a.b, a.bin): T for T in todo}
            for k, f in enumerate(as_completed(fut)):
                T = fut[f]
                try:
                    i = f.result(); print('%3d/%d %s %s: %d files, %d records, %d kept, %d steps, %.0f s (total %.0f min)' % (k + 1, len(todo), i['cell'], i['test'], i['files'], i['records'], i['kept'], i['steps'], i['seconds'], (time.time() - t0) / 60), flush=True)
                except Exception as e:
                    print('FAILED %s %s: %r' % (T['cell'], T['test'], e), flush=True)
    else:
        assemble(a.a, a.b)


if __name__ == '__main__':
    main()
