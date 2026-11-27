"""MT-TDFN model on the dynamic validation profile (block D) against the measurement.

    python run_validation_profile.py [seconds of the profile, default 1800] [parameter file]

The block is: 1 h of rest at full charge, discharge of 3 A h at 1C, 1 h of rest, the dynamic profile (1 s steps), 1 h of rest.
The model is run with the profile current of `data/FC4680_block_D_validation_profile.csv`; the measured voltage is read from
`data/FC4680_block_D.csv.gz`. The profile entered no identification step.
Prints the rms and the largest voltage error over the profile on a 1 s grid, and writes `validation_profile_result.json`.
"""
import sys, os, json, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'model'))
import numpy as np, pandas as pd
from mt import build, cr
from ddfnt import run_profile

n_prof = float(sys.argv[1]) if len(sys.argv) > 1 else 1800.0
kwf = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, '..', 'parameters', 'mt_tdfn_parameters.json')
kw = json.load(open(kwf)); NX = tuple(kw.pop('NX', (1, 6, 3, 6, 1)))
D = os.path.join(HERE, '..', 'data')
P = np.loadtxt(os.path.join(D, 'FC4680_block_D_validation_profile.csv'), delimiter=',', skiprows=1)
t_dis = 3.0 / 15.13 * 3600.0
S = [[3600.0, 0.0], [t_dis, -15.13], [3600.0, 0.0]]; t_prof0 = 3600.0 + t_dis + 3600.0
for v in P[:int(n_prof), 1]:                                   # current in A, negative = discharge
    if len(S) > 3 and abs(S[-1][1] - v) < 1e-9: S[-1][0] += 1.0
    else: S.append([1.0, v])
t0 = time.time(); m, A = build(T_amb=24.0, NX=NX, **kw)
prof = [(dur, cr(m, -i) if i != 0 else 1e-9) for dur, i in S]
h = run_profile(m, prof, dt_first=1e-3, dt_max=30.0, dV_max=0.01, V_min=1.5, V_max=4.0)
tm_ = np.asarray(h['t']) - t_prof0; Vm_ = np.asarray(h['V']); Tm_ = np.asarray(h['Tcan']) - 273.15
d = pd.read_csv(os.path.join(D, 'FC4680_block_D.csv.gz'))
T0 = 7971.576                                                   # start of the profile in the measured file (s)
t = d.time_s.values - T0; V = d.voltage_V.values
grid = np.arange(0.5, n_prof, 1.0); idx = np.searchsorted(t, grid)
Vmeas = np.array([V[max(i - 20, 0):i].mean() for i in idx])    # mean of the last 20 ms before each grid point
err = np.interp(grid, tm_, Vm_) - Vmeas
out = dict(seconds=n_prof, rms_mV=float(np.sqrt(np.mean(err**2)) * 1e3), max_mV=float(np.abs(err).max() * 1e3),
           mean_voltage_V=float(Vmeas.mean()), run_time_s=time.time() - t0, t=grid.tolist(), V_model=np.interp(grid, tm_, Vm_).tolist(), V_measured=Vmeas.tolist())
json.dump(out, open('validation_profile_result.json', 'w'))
print('profile seconds %d   rms %.1f mV (%.2f %% of the mean voltage)   largest %.1f mV   run time %.0f s' % (n_prof, out['rms_mV'], 100 * out['rms_mV'] / 1e3 / out['mean_voltage_V'], out['max_mV'], out['run_time_s']))
