"""Electrode potentials, electrode capacities and stoichiometry windows of the Tesla 4680 cell.

    python calibration/nmc_electrodes.py            # fit and compare with the released table
    python calibration/nmc_electrodes.py --write    # write data/parameters/potentials_nmc.csv

1. Potentials: three-electrode cell of Ank et al. (2023) at C/43, mean of charge and discharge at equal
   charge (data/ank2023_processed/three_electrode_c43.csv).
2. Capacities: the C/20 curve of the tested cell (mean of charge and discharge) is described by
       U_cell(Q) = U+(q+ + Q/s+) - U-(q- + Q/s-)
   with the measured potentials against the areal charge q. Offsets q and electrode areas s are fitted.
3. Stoichiometry of the anode: the central step of the measured potential is set to its place in the
   graphite potential of About:Energy, which makes 5.412 mAh/cm2 the areal capacity at full lithiation.
   Stoichiometry of the cathode: capacity of the loading, and 0.265 at full charge.

Outside the measured range the potentials are extended as described in Section S5.1 of the Supplementary
Material. The two scales of stoichiometry have no influence on the cell voltage.
"""
import csv
import os
import re
import sys

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares
from scipy.signal import savgol_filter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "models"))

from byd4680_params import ocp_graphite_aboutenergy as u_graphite      # noqa: E402
from gw4680 import ocp_nmc811_chen2020 as u_nmc                        # noqa: E402

DATA = os.path.join(ROOT, "data", "ank2023_processed")
TABLE = os.path.join(ROOT, "data", "parameters", "potentials_nmc.csv")
Q_FULL_ANODE = 5.412            # mAh/cm2 at theta = 1 of the anode
Q_CATHODE = 35.72357            # Ah, cathode capacity of the loading
X_EMPTY, Y_FULL = 0.002, 0.265  # anode at 0 %, cathode at 100 % state of charge


def table(name):
    with open(os.path.join(DATA, name)) as f:
        head = [x for x in f if x[0] == "#"]
    with open(os.path.join(DATA, name)) as f:
        rows = np.array([[float(v) for v in r] for r in csv.reader(x for x in f if x[0] in "0123456789")])
    return rows, " ".join(head)


def charge_and_discharge(head):
    """The two amounts of charge that the header of a table states."""
    return [float(re.search(w + r" ([\d.]+) ", head).group(1)) for w in ("Charge", "discharge")]


def measured_potentials():
    """U-(q) and U+(q) in V, q in mAh/cm2 from the discharged state, with the extensions."""
    d, head = table("three_electrode_c43.csv")
    q_end = np.mean(charge_and_discharge(head))
    q = d[:, 0] * q_end
    smooth = lambda y: PchipInterpolator(q[::10], savgol_filter(y, 25, 2)[::10])
    fc, fa = smooth(0.5 * (d[:, 1] + d[:, 3])), smooth(0.5 * (d[:, 2] + d[:, 4]))
    theta = lambda z: X_EMPTY + z / Q_FULL_ANODE                   # anode, for the shape above the end
    y = lambda z: 0.8190 - z / 7.9                                 # cathode, for the shape outside

    def u_neg(z):
        above = fa(q_end) + u_graphite(np.clip(theta(z), 0.01, 0.98)) - u_graphite(theta(q_end))
        return np.where(z < 0.0, fa(0.0) - 60.0 * z, np.where(z > q_end, above, fa(np.clip(z, 0.0, q_end))))

    def u_pos(z):
        below = u_nmc(np.clip(y(z), 0.0, 0.999)) - u_nmc(0.8190) + fc(0.0)
        above = u_nmc(np.clip(y(z), 1e-3, 1.0)) - u_nmc(y(q_end)) + fc(q_end)
        return np.where(z < 0.0, below, np.where(z > q_end, above, fc(np.clip(z, 0.0, q_end))))

    return u_neg, u_pos, q_end


def fit(branch="mean"):
    """Fit of the C/20 curve: 'mean', 'charge' or 'discharge'."""
    d, head = table("pocv_c20.csv")
    qc, qd = charge_and_discharge(head)
    x = np.linspace(0.0, 1.0, len(d))
    v, Q = {"charge": (d[:, 1], qc), "discharge": (d[:, 2], qd),
            "mean": (0.5 * (d[:, 1] + d[:, 2]), 0.5 * (qc + qd))}[branch]
    u_neg, u_pos, q_end = measured_potentials()
    w = (x > 0.02) & (x < 0.995)
    s = x[w] * Q
    error = lambda z: (u_pos(z[2] + s / z[3]) - u_neg(z[0] + s / z[1]) - v[w]) * 1e3        # mV
    r = least_squares(lambda z: error(z) / 5.0, [-0.03, 4.7, -0.4, 4.7], x_scale=[0.05, 0.2, 0.1, 0.2])
    q_neg, s_neg, q_pos, s_pos = r.x                               # mAh/cm2 and 1000 cm2
    Q_an = Q_FULL_ANODE * s_neg
    y_empty = Y_FULL + Q / Q_CATHODE
    t = np.unique(np.r_[np.linspace(0.0, 0.06, 3001), np.linspace(0.06, 1.0, 4001)])
    ua = u_neg(q_neg + (t - X_EMPTY) * Q_an / s_neg)
    uc = u_pos(q_pos + (y_empty - t) * Q_CATHODE / s_pos)
    # Below theta = 0.035, 3 % of the charge, the anode potential follows from the C/20 curve.
    q = np.clip((t - X_EMPTY) * Q_an, 0.0, None)
    low = np.interp(y_empty - q / Q_CATHODE, t, uc) - np.interp(q / Q, x, savgol_filter(v, 9, 2))
    low = np.where(t < X_EMPTY, low[np.argmax(t >= X_EMPTY)] + 400.0 * (X_EMPTY - t), low)
    k = np.clip((0.035 - t) / 0.01, 0.0, 1.0)
    ua = np.where(t < 0.035, k * low + (1.0 - k) * ua, ua)
    ua = np.minimum(ua, 3.0) - 0.082 * np.exp(np.clip((t - 1.0) / 0.01, -60.0, 2.0))      # zero at theta = 1
    return dict(theta=t, u_neg=ua, u_pos=uc, Q=Q, Q_anode=Q_an, x_full=X_EMPTY + Q / Q_an, y_empty=y_empty,
                area_neg=1e3 * s_neg, area_pos=1e3 * s_pos, rms=float(np.sqrt(np.mean(error(r.x) ** 2))),
                range_neg=(X_EMPTY - q_neg * s_neg / Q_an, X_EMPTY + (q_end - q_neg) * s_neg / Q_an),
                range_pos=(y_empty - (q_end - q_pos) * s_pos / Q_CATHODE, y_empty + q_pos * s_pos / Q_CATHODE))


def write(f, path=TABLE):
    """401 points: spacing 0.0005 up to 0.05, 0.0032 above. Linear interpolation within 1.4 mV."""
    g = np.r_[np.linspace(0.0, 0.05, 101), np.linspace(0.05, 1.0, 301)[1:]]
    ua, uc = np.interp(g, f["theta"], f["u_neg"]), np.interp(g, f["theta"], f["u_pos"])
    (a0, a1), (c0, c1) = f["range_neg"], f["range_pos"]
    with open(path, "w", newline="") as h:
        h.write("# Open-circuit potentials of the electrodes of the Tesla 4680 cell, 25 degC, against the "
                "stoichiometry of each electrode.\n"
                "# Source: raw data of the three-electrode cell of Ank et al. (2023), charge and discharge at C/43, "
                "doi:10.14459/2023mp1725661, CC BY 4.0; mean of both directions at equal charge.\n"
                f"# Measured range: negative electrode {a0:.3f} to {a1:.3f} (below 0.035 the potential follows from the "
                f"C/20 curve of the cell), positive electrode {c0:.3f} to {c1:.3f}. Outside it: extension as described in "
                "the Supplementary Material of the paper, Section S5.1.\n"
                "# origin: M = measured, C = from the C/20 curve of the cell, X = extension. Interpolate linearly.\n")
        w = csv.writer(h, lineterminator="\n")
        w.writerow(["stoichiometry", "U_negative_V", "origin_negative", "U_positive_V", "origin_positive"])
        for x, a, c in zip(g, ua, uc):
            na = "X" if x < X_EMPTY or x > a1 else ("C" if x < 0.035 else "M")
            w.writerow([f"{x:.6f}", f"{a:.5f}", na, f"{c:.5f}", "M" if c0 <= x <= c1 else "X"])


if __name__ == "__main__":
    for b in ("mean", "charge", "discharge"):
        r = fit(b)
        print(f"{b:9s} C/20 {r['Q']:.3f} Ah: cycling graphite {r['Q_anode']:.2f} Ah, areas {r['area_neg']:.0f} and "
              f"{r['area_pos']:.0f} cm2, rms {r['rms']:.1f} mV")
    f = fit()
    print(f"windows: anode {X_EMPTY} to {f['x_full']:.6f}, cathode {Y_FULL} to {f['y_empty']:.6f}")
    if "--write" in sys.argv:
        write(f)
        print("written:", os.path.relpath(TABLE))
    old = np.array([[float(v) for v in (r[0], r[1], r[3])] for r in csv.reader(open(TABLE)) if r[0][0] in "0123456789"])
    for k, name in ((1, "u_neg"), (2, "u_pos")):
        e = 1e3 * (np.interp(old[:, 0], f["theta"], f[name]) - old[:, k])
        print(f"largest difference from the released table, {name}: {np.abs(e).max():.3f} mV")
