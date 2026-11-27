"""One current pulse with the MT-TDFN model.

    python run_pulse.py                 # 1C discharge pulse of 10 s at 50 % SOC, 60 s of rest
    python run_pulse.py 13.95 -15.3     # charge removed before the pulse (A h), pulse current (A, positive = discharge)

Prints the rest voltage and the voltage and apparent resistance at 1 ms, 1 s and 10 s of the pulse.
"""
import sys, os, json, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'model'))
import numpy as np
from simlib import pulse

Q = float(sys.argv[1]) if len(sys.argv) > 1 else 7.6        # A h removed from the full cell (7.6 A h = 50 % SOC)
I = float(sys.argv[2]) if len(sys.argv) > 2 else 15.3       # A, positive = discharge
kw = json.load(open(os.path.join(HERE, '..', 'parameters', 'mt_tdfn_parameters.json')))
t0 = time.time()
h, Vr = pulse(Q, I, dur=10.0, rest=60.0, **kw)
t = np.asarray(h['t']); V = np.asarray(h['V'])
print('rest voltage before the pulse: %.4f V' % Vr)
for ts in (1e-3, 1.0, 10.0):
    v = float(np.interp(ts, t, V)); print('t = %6.3f s   V = %.4f V   (Vrest - V)/I = %.2f mOhm' % (ts, v, (Vr - v) / I * 1e3))
print('voltage 60 s after the pulse: %.4f V' % V[-1])
print('run time %.0f s' % (time.time() - t0))
