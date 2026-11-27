import sys, subprocess, json
from concurrent.futures import ThreadPoolExecutor
qf, kwf = sys.argv[1], sys.argv[2]; rest = sys.argv[3] if len(sys.argv) > 3 else '10800'; P = int(sys.argv[4]) if len(sys.argv) > 4 else 2
jobs = []
for line in open(qf):
    line = line.strip()
    if not line: continue
    tag, I, ov = line.split(None, 2)
    jobs.append((tag, I, ov))
def run(j):
    tag, I, ov = j
    r = subprocess.run(['python3', 'ccq.py', tag, I, kwf, ov, rest], capture_output=True, text=True)
    with open('q.log', 'a') as f: f.write((r.stdout.strip() or ('ERR ' + tag + ' ' + r.stderr[-400:])) + '\n')
with ThreadPoolExecutor(P) as ex: list(ex.map(run, jobs))
