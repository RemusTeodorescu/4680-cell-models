"""Calibration of the parameter set of the BYD FC4680 cell on the 1C and 2C discharges of cell c1.

    python calibration/calibrate_lfp.py                  # cost and errors of the calibrated set, tests on the other data
    python calibration/calibrate_lfp.py --starts 20      # searches from random starting points, on all processors
    python calibration/calibrate_lfp.py --profiles       # profiles of the cost and 95 % intervals
    python calibration/calibrate_lfp.py --data c3        # calibration on another test (c3, c1_fixture2)

Searches, profiles and the runs of the calibrated set are written to calibration/output/.

Three parameters: factor f_D on the transferred diffusivity of the cathode, its activation energy E_a (kJ/mol)
and the width w of the end-of-lithiation term. The conductance of the fixture hA follows from the energy
balance over the two cycles (Equation 13 of the paper) and the heat capacity C of the cell from the measured
cooling time constant. The contact resistance is zero.

Data in the cost: can temperature and voltage up to 2.8 V, charge at 2.8 V and at 2.0 V and the peak of the
temperature, at both rates. A search takes about 1 min.
"""
import argparse
import functools
import gzip
import os
from multiprocessing import Pool

import numpy as np
from scipy.optimize import brentq

import common
from common import (GRIDS, Parameter, correlations, effective_number, fit, interval, limit_factor,
                    random_start, rms, write_rows)

import byd4680_params as B                          # noqa: E402
import byd_parts as BP                              # noqa: E402
from fast_dfn import run_profile                    # noqa: E402
from gw2d import CATHODE, GuWang2D, two_node_R_int  # noqa: E402

PARAMETERS = {
    "f_D": Parameter("log10", -1.2, 0.8, 0.02, 0.1, (-0.8, 0.6)),
    "E_a": Parameter("linear", 0.0, 80.0, 1.0, 5.0, (1.0, 60.0)),
    "w": Parameter("linear", 0.02, 0.4, 0.003, 0.03, (0.04, 0.36)),
}
CALIBRATED = dict(f_D=0.729753, E_a=22.6040, w=0.202421)
SCALE = dict(T=0.5, V=20.0, Q=0.1, peak=0.5)                    # K, mV, Ah, K
# file, measured cooling time constant in s, steps of the 1C and 2C discharges, steps of the cycles for the energy balance
TESTS = {"c1": ("bench/fc4680_c1_1C_2C.csv", 935.0, (3, 7), ((1, 4), (5, 8))),
         "c3": ("bench/fc4680_c3_1C_2C.csv.gz", 1048.0, (4, 8), ((4, 7),)),
         "c1_fixture2": ("bench/fc4680_c1_fixture2_1C_2C.csv.gz", 1278.0, (4, 8), ((4, 7),))}
PROFILES = dict(f_D=(0.35, 0.45, 0.55, 0.63, 0.85, 1.0, 1.2, 1.5, 1.9), E_a=(0.0, 5.0, 10.0, 15.0, 19.0, 27.0, 32.0, 38.0, 45.0),
                w=(0.11, 0.14, 0.17, 0.235, 0.27, 0.31))


@functools.lru_cache(None)
def measurement(name):
    """Discharges and rests at 1C and 2C, with the temperature as the rise over its mean in the last 600 s before
    the discharge, and the conductance of the fixture from the energy balance (Equation 13 of the paper)."""
    file, tau, discharges, cycles = TESTS[name]
    path = os.path.join(common.DATA, file)
    with (gzip.open if path.endswith("gz") else open)(path, "rt") as f:
        rows = [x.split(",") for x in f if x[0] in "0123456789"]
    a = np.array([[float(r[k]) for k in (0, 2, 3, 4, 5, 6, 7, 8, 9, 10)] for r in rows])
    step, t, ts, I, V, charge, energy = a[:, :7].T
    T = a[:, 7:10].mean(axis=1)
    d = dict(tau=tau, hA=[])
    for c, k in zip((1, 2), discharges):
        s, r = step == k, step == k + 1
        ts[r] = np.linspace(ts[r][0], ts[r][-1], r.sum())     # the stamps are whole seconds, the sampling is 10 Hz
        T0 = T[step == k - 1][-600:].mean()
        d[c] = dict(I=float(-np.median(I[s])), T0=T0, t=ts[s], V=V[s], dT=T[s] - T0,
                    Q=np.r_[0.0, np.cumsum(-I[s][1:] * np.diff(ts[s])) / 3600.0], t_rest=ts[r], V_rest=V[r], dT_rest=T[r] - T0)
    for (first, last), c in zip(cycles, (1, 2)):
        E = Q = 0.0                                   # Wh and Ah, charge minus discharge
        for k in range(first, last + 1):
            sign = np.sign(np.median(I[step == k]))
            E, Q = E + sign * energy[step == k][-1], Q + sign * charge[step == k][-1]
        if Q > 0.1:                                   # charge that remains in the cell after the 2C cycle
            E -= 3.2 * Q
        w = (step >= first) & (step <= last)
        d["hA"].append(3600.0 * E / np.trapezoid(T[w] - d[c]["T0"], t[w]))
    return d


def model(x, name="c1", c=1, grid="coarse", C_cell=None):
    """The cell in the fixture of the test `name`. The heat capacity of the cell follows from the cooling of this
    test, unless C_cell is given."""
    d = measurement(name)
    r = BP.CAN_OD / 2.0
    area = 2.0 * np.pi * r * BP.CAN_H + 2.0 * np.pi * r ** 2
    hA, T = float(np.mean(d["hA"])), (B.T_AMBIENT_BENCH if name == "c1" else d[c]["T0"]) + 273.15
    p = B.params_byd4680(C_rate=1.0, two_node=True, two_node_A_ext=area, particle_closure="quartic", heat_ocp="mean",
                         T0=T, Ta=T, h_can=hA / area, series_heat=True, series_R_roll=BP.build().R_collect_mean)
    ca = p.layer(CATHODE)
    ca.Ds, ca.Eact_Ds = ca.rs ** 2 / 3637.0 * x["f_D"], 1e3 * x["E_a"]
    p.ocp_pos = lambda th: B._ocp_lfp_guarded(th) - B.OCP_DROP_A * np.clip(1.0 - (1.0 - np.asarray(th, float)) / x["w"], 0.0, None) ** B.OCP_DROP_N
    m = GuWang2D(p, nx_per_layer=GRIDS[grid], ny=1)
    C_roll = float((m.rho_cp * m.m.V).sum())
    R_int = two_node_R_int(p.roll_r_core, p.roll_r_out, m.lam_radial, p.roll_height)

    def cooling(C):                                   # slow time constant of the two-node balance
        a = np.array([[-1.0 / C_roll, 1.0 / C_roll], [1.0 / (C - C_roll), -(1.0 + hA * R_int) / (C - C_roll)]]) / R_int
        return -1.0 / np.linalg.eigvals(a).real.max()

    C = C_cell or brentq(lambda C: cooling(C) - d["tau"], 1.001 * C_roll, 900.0)
    p.two_node_C_can = C - C_roll
    m = GuWang2D(p, nx_per_layer=GRIDS[grid], ny=1)
    m.fixture = dict(hA=hA, C=C)
    return m


def discharge(x, name="c1", c=1, grid="coarse", rest=300.0, particles="quartic", C_cell=None):
    I = measurement(name)[c]["I"]
    dV = 0.004 if grid == "coarse" else 0.002
    for V_min in (2.0, 2.2, 2.5, 2.8):                # the discharge may end before 2.0 V
        m = model(x, name, c, grid, C_cell)
        try:
            a = run_profile(m, [(1.3 * 3600.0 * 15.3 / I, I / m.p.capacity_Ah)], dt_first=0.05, dt_max=20.0 * 15.3 / I,
                            dV_max=dV, V_min=V_min, V_max=5.0, event=True, particles=particles)
            break
        except RuntimeError:
            continue
    else:
        raise RuntimeError("no solution")
    b = run_profile(m, [(rest, 0.0)], dt_first=0.02, dt_max=30.0, dV_max=0.01, V_max=5.0, u0=m.u_final, event=True,
                    particles=particles)
    t_end, Ta = a["t"][-1], m.p.Ta
    return dict(c=c, t=np.r_[a["t"], t_end + b["t"]], dT=np.r_[a["Tcan"], b["Tcan"]] - Ta, t_end=t_end, Q=a["Q_Ah"], V=a["V"],
                V_min=V_min, t_rest=b["t"], V_rest=b["V"], fixture=m.fixture)


def charge_at(V, Q, level):
    k = int(np.argmax(V <= level))
    return None if V[k] > level else float(np.interp(-level, [-V[k - 1], -V[k]], [Q[k - 1], Q[k]]))


def compare(r, name="c1"):
    d = measurement(name)[r["c"]]
    k = int(np.argmax(d["V"] <= 2.8))
    t = np.linspace(0.0, min(d["t"][k], r["t_end"]), 150)
    Q = np.linspace(0.3, min(r["Q"][-1], d["Q"][k]), 200)
    Q28 = charge_at(r["V"], r["Q"], 2.8) or r["Q"][-1]
    Q20 = charge_at(r["V"], r["Q"], 2.0) or r["Q"][-1] + (0.0 if r["V_min"] <= 2.01 else 1.0)
    peak = max(d["dT"].max(), d["dT_rest"].max())
    return dict(T=np.interp(t, r["t"], r["dT"]) - np.interp(t, d["t"], d["dT"]), V=1e3 * (np.interp(Q, r["Q"], r["V"]) - np.interp(Q, d["Q"], d["V"])),
                Q28=Q28 - d["Q"][k], Q20=Q20 - d["Q"][-1], peak=r["dT"].max() - peak)


def residuals(x, name="c1", rates=(1, 2), grid="coarse"):
    """Residuals of Equation (12) of the paper; the cost J is the sum of their squares."""
    out = []
    for c in rates:
        try:
            e = compare(discharge(x, name, c, grid), name)
        except RuntimeError:
            return np.full(353 * len(rates), 5.0)
        out += [e["T"] / SCALE["T"] / np.sqrt(len(e["T"])), e["V"] / SCALE["V"] / np.sqrt(len(e["V"])),
                [e["Q28"] / SCALE["Q"], e["Q20"] / SCALE["Q"], e["peak"] / SCALE["peak"]]]
    return np.concatenate(out)


def search(x0, free=tuple(PARAMETERS), name="c1"):
    return fit(functools.partial(residuals, name=name), x0, free, PARAMETERS, tol=3e-4, max_nfev=60)


def one_start(i):
    x0 = random_start(PARAMETERS, 500 + i)
    return x0, search(x0)


def one_profile_point(a):
    name, value = a
    return name, value, search(dict(CALIBRATED, **{name: value}), [k for k in PARAMETERS if k != name])


def text(x):
    return "  ".join(f"{k} {x[k]:.4g}" for k in PARAMETERS)


def report(x, grid):
    print(f"{text(x)}\ncost J = {np.sum(residuals(x) ** 2):.2f} (search grid)\nerrors on the grid '{grid}':")
    C_cell = model(x).fixture["C"]
    s = np.geomspace(0.1, 3590.0, 500)
    rows = []
    for name in TESTS:                                # c1: calibration; the others: test, only hA is taken from their data
        for c in (1, 2):
            r = discharge(x, name, c, grid, rest=3600.0, C_cell=C_cell)
            e, d = compare(r, name), measurement(name)[c]
            peak = max(d["dT"].max(), d["dT_rest"].max())
            t = np.linspace(0.0, d["t"][-1], 200)
            eT = np.interp(t, r["t"], r["dT"]) - np.interp(t, d["t"], d["dT"])
            n = len(r["V"])
            rows += [[name, f"{c}C", "discharge", f"{r['t'][i]:.2f}", f"{r['V'][i]:.5f}", f"{r['Q'][i]:.4f}", f"{r['dT'][i]:.3f}"] for i in range(n)]
            rows += [[name, f"{c}C", "rest", f"{r['t_rest'][i]:.3f}", f"{r['V_rest'][i]:.5f}", "", f"{r['dT'][n + i]:.3f}"]
                     for i in range(len(r["t_rest"]))]
            print(f"  {name:11s} {c}C  hA {r['fixture']['hA']:.3f} W/K: temperature {rms(eT):.1f} K, peak {r['dT'].max():.1f} (measured {peak:.1f}) K, "
                  f"voltage {rms(e['V']):.0f} mV, charge at 2.8 V {e['Q28']:+.2f} Ah and at 2.0 V {e['Q20']:+.2f} Ah")
    write_rows("lfp_runs_calibrated.csv", ["test", "rate", "phase", "time_s", "voltage_V", "charge_Ah", "dT_can_K"], rows)
    for particles in ("quartic", "resolved"):
        e = []
        for c in (1, 2):
            r, d = discharge(x, "c1", c, grid, rest=3600.0, particles=particles), measurement("c1")[c]
            e.append(rms(1e3 * (np.interp(s, r["t_rest"], r["V_rest"]) - np.interp(s, d["t_rest"], d["V_rest"]))))
        print(f"  c1, rest of 1 h after 1C and 2C, {particles} particles: voltage {e[0]:.0f} and {e[1]:.0f} mV")


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--grid", choices=tuple(GRIDS), default="paper")
    a.add_argument("--starts", type=int, default=0)
    a.add_argument("--profiles", action="store_true")
    a.add_argument("--data", choices=("c3", "c1_fixture2"))
    a = a.parse_args()
    if a.starts:
        rows = []
        with Pool() as pool:
            for x0, r in pool.imap(one_start, range(a.starts)):
                print(f"J {r['J']:8.3f}  {text(r['x'])}   from {text(x0)}", flush=True)
                rows.append([f"{r['J']:.4f}"] + [f"{r['x'][k]:.6g}" for k in PARAMETERS] + [f"{x0[k]:.6g}" for k in PARAMETERS])
        write_rows("lfp_starts.csv", ["J", *PARAMETERS, *(f"start_{k}" for k in PARAMETERS)], rows)
    elif a.data:
        r = min((search(x0, name=a.data) for x0 in (CALIBRATED, dict(f_D=1.0, E_a=10.0, w=0.12))), key=lambda r: r["J"])
        print(f"calibration on {a.data}: J {r['J']:.2f}  {text(r['x'])}")
    elif a.profiles:
        best = search(CALIBRATED)
        e = [compare(discharge(best["x"], "c1", c)) for c in (1, 2)]
        n = sum(effective_number(q["T"]) + effective_number(q["V"]) + 3.0 for q in e)
        limit = best["J"] * limit_factor(n, len(PARAMETERS))
        print(f"minimum {best['J']:.3f} at {text(best['x'])}; {n:.0f} independent residuals, limit of the cost {limit:.2f}")
        print("correlations", np.round(correlations(best["jac"]), 2).tolist())
        rows = [[k, f"{best['x'][k]:.6g}", f"{best['J']:.4f}"] + [f"{best['x'][q]:.6g}" for q in PARAMETERS] for k in PARAMETERS]
        with Pool() as pool:
            for name, value, r in pool.imap(one_profile_point, [(k, float(v)) for k in PROFILES for v in PROFILES[k]]):
                rows.append([name, f"{value:.6g}", f"{r['J']:.4f}"] + [f"{r['x'][q]:.6g}" for q in PARAMETERS])
        for k, p in PARAMETERS.items():
            q = [(p.forward(float(r[1])), float(r[2])) for r in rows if r[0] == k]
            lo, hi = interval(*zip(*q), p.forward(best["x"][k]), limit)
            print(f"{k}: {best['x'][k]:.4g}, 95 % interval {p.back(lo):.4g} to {p.back(hi):.4g}")
        write_rows("lfp_profiles.csv", ["profile", "value", "J", *PARAMETERS], rows)
    else:
        report(CALIBRATED, a.grid)


if __name__ == "__main__":
    main()
