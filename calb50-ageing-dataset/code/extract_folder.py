#!/usr/bin/env python3
"""Read the raw Neware workbooks of C12, C13, C14, C15, C33, C34 from their folders (read only) and write reduced tables,
with the same steps as for C17 to C32 (build_dataset.extract_test). Only the row reader differs (Python instead of C).
usage: python extract_folder.py RAWDIR OUTDIR --cells C12,C13 [--jobs 12]    finished tests are skipped"""
import os, re, sys, json, time, glob, argparse, traceback, zipfile
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_dataset as B

_c = re.compile(rb'<c r="([A-Z]+)(\d+)"([^>]*)>(?:<v>([^<]*)</v>)?')


def stream_sheet(x, part, ncol, _unused=None):
    out = []; tail = b''
    with x.open(part) as f:
        while True:
            b = f.read(1 << 24); buf = tail + b
            if not buf: break
            k = buf.rfind(b'</row>')
            if k < 0:
                if not b: break
                tail = buf; continue
            blk, tail = buf[:k + 6], buf[k + 6:]
            m = _c.findall(blk)
            if m:
                L, R, A, V = zip(*m)
                R = np.array(R, dtype='S10').astype(np.int64); lo = R[0]
                lut = {n: (ord(n) - 65 if len(n) == 1 else 99) for n in set(L)}
                col = np.array([lut[n] for n in L]); V = np.array([v or b'nan' for v in V])
                st = np.array([b't="s"' in a for a in A])
                num = V.astype(float)
                a = np.full((R[-1] - lo + 1, ncol + 1), np.nan); a[:, 0] = 0
                ok = col < ncol; a[R[ok] - lo, col[ok] + 1] = num[ok]
                h = (col == 0) & st; a[R[h] - lo, 0] = 1
                present = np.zeros(len(a), bool); present[R - lo] = True
                out.append(a[present])
            if not b: break
    return np.concatenate(out) if out else np.zeros((0, ncol + 1))


class Folder:
    """Gives extract_test the files of a folder as if they were in a zip."""
    def __init__(self, root): self.root = root
    def read(self, fn):
        for k in range(5):
            try:
                with open(os.path.join(self.root, *fn.split('/')), 'rb') as f: return f.read()
            except OSError:
                if k == 4: raise
                time.sleep(20)


def tests(root, cells):
    T = {}
    for p in glob.glob(os.path.join(root, '*', '**', '*.xlsx'), recursive=True):
        n = os.path.relpath(p, root).replace('\\', '/'); cell = n.split('/')[0].split('_')[0]
        if cell not in cells or os.path.basename(n).startswith('~') or 'Copy' in n: continue
        base = re.sub(r'(_\d+)?\.xlsx$', '', os.path.basename(n))
        T.setdefault((cell, base, os.path.dirname(n)), []).append((n, os.path.getsize(p)))
    best, dup = {}, []
    for (c, b, d), F in sorted(T.items()):
        s = sum(z for _, z in F)
        if (c, b) in best: dup.append((c, b, d))
        if (c, b) not in best or s > best[(c, b)][1]: best[(c, b)] = (d, s, F)
    num = lambda f: int((re.search(r'_(\d+)\.xlsx$', f) or [0, 0])[1])
    return [dict(cell=c, test=b, folder=d, size=s, files=sorted((f for f, _ in F), key=num)) for (c, b), (d, s, F) in best.items()], dup


_plan0 = B.step_plan


def step_plan(x, sm, ss):
    """Reference-test steps = all steps before the 100 A discharge that precedes the first fast charge (28 Dec: some plans
    of C13 and C33 discharge at 100 A inside the reference test, which the first rule took for the start of ageing)."""
    plan, rpt, meta = _plan0(x, sm, ss); p = [k for k, (n, t, c) in plan.items() if n == 'Pulse']
    return (plan, {k for k in plan if k < min(p) - 1}, meta) if p else (plan, rpt, meta)


def one(root, T, out):
    B.step_plan = step_plan
    B.stream_sheet = stream_sheet
    B.zipfile = type('Z', (), dict(ZipFile=staticmethod(lambda a: Folder(a) if isinstance(a, str) else zipfile.ZipFile(a))))
    try:
        i = B.extract_test(root, T, out, None); return dict(cell=T['cell'], test=T['test'], files=i['files'], records=i['records'], kept=i['kept'], seconds=i['seconds'])
    except Exception:
        return dict(cell=T['cell'], test=T['test'], error=traceback.format_exc()[-600:])


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('root'); p.add_argument('out'); p.add_argument('--cells', required=True); p.add_argument('--jobs', type=int, default=12); p.add_argument('--tests', default=''); a = p.parse_args()
    if os.name == 'nt':
        import ctypes; ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)  # below normal, so that other programs stay quick
    os.makedirs(a.out, exist_ok=True); L, dup = tests(a.root, set(a.cells.split(','))); L = [t for t in L if not a.tests or t['test'] in a.tests.split(',')]
    todo = sorted((t for t in L if not os.path.exists(os.path.join(a.out, t['cell'], t['test'] + '_info.json'))), key=lambda t: -t['size'])
    log = open(os.path.join(a.out, 'extract_log.txt'), 'a', buffering=1)
    def say(s): s = time.strftime('%H:%M:%S ') + s; print(s, flush=True); log.write(s + '\n')
    say('%d tests, %.0f GB to read, %d finished before; stored twice: %s' % (len(todo), sum(t['size'] for t in todo) / 1e9, len(L) - len(todo), dup))
    bad = 0
    with ProcessPoolExecutor(a.jobs) as ex:
        F = [ex.submit(one, a.root, t, a.out) for t in todo]
        for n, f in enumerate(as_completed(F), 1):
            r = f.result(); bad += 'error' in r; say('%d/%d %s' % (n, len(todo), json.dumps(r)))
    say('FINISHED, %d errors' % bad); sys.exit(1 if bad else 0)
