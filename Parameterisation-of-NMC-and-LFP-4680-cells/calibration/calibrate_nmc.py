"""Calibration of the parameter set of the Tesla 4680 cell on the data of Ank et al. (2023).

    python calibration/calibrate_nmc.py                  # cost and errors of the calibrated set, tests on unused data
    python calibration/calibrate_nmc.py --set transferred
    python calibration/calibrate_nmc.py --starts 20      # searches from random starting points, on all processors
    python calibration/calibrate_nmc.py --profiles       # profiles of the cost and 95 % intervals

Searches, profiles and the runs of the calibrated set are written to calibration/output/.

Four parameters: diffusion time of the cathode tau_c (s), its activation energy E_a (kJ/mol), contact
resistance of the test holder R_c (mOhm, heat only) and factor f_e on the electrolyte transport in both
electrodes. The potentials, the capacity of the cycling graphite and the stoichiometry windows come from
nmc_electrodes.py, the exchange current densities from O'Regan et al. (2022); they are fixed here.

Data in the cost: can temperature, voltage and charge of the 1C and 2C charges with 1800 s of rest, and the
resistance 0.1 and 10 s after a current step (1C discharge pulses at 20, 40, 60 and 80 % state of charge and
25 degC; end of the two charges). A search takes 2 to 5 min.
"""
import argparse
from multiprocessing import Pool

import numpy as np

from common import (GRIDS, Parameter, correlations, effective_number, fit, interval, limit_factor,
                    random_start, rms, table, write_rows)

import gw4680 as G                                  # noqa: E402
from fast_dfn import run_profile                    # noqa: E402
from gw2d import ANODE, CATHODE, GuWang2D           # noqa: E402

PARAMETERS = {
    "tau_c": Parameter("log", np.log(200.0), np.log(2e5), 0.03, 0.3, (np.log(1000.0), np.log(40000.0))),
    "R_c": Parameter("linear", 0.0, 5.0, 0.03, 0.3, (0.0, 3.5)),
    "E_a": Parameter("linear", 0.0, 80.0, 0.6, 6.0, (0.0, 50.0)),
    "f_e": Parameter("log10", -1.0, 1.0, 0.02, 0.2, (-0.5, 0.4)),
}
CALIBRATED = dict(tau_c=4421.6, R_c=1.74741, E_a=2.52958, f_e=0.541167)
TRANSFERRED = dict(tau_c=G.TAU_C_POS_TRANSFERRED, R_c=0.0, E_a=12.0, f_e=1.0)
I_C3, I_C20, I_PULSE, I_STEP = 7.261, 1.121, 22.096, 7.365      # A: C/3, C/20, 1C pulse, change of state of charge
T_CHAMBER = 25.01                                               # degC, contact sensor at rest before the 1C charge
PULSE_SOC, STEP_TIMES = (20, 40, 60, 80), (0.1, 10.0)
SCALE = dict(T=0.5, V=20.0, Q=0.1, peak=0.5, R=0.25)            # K, mV, Ah, K, mOhm
TEMPERATURE = 6                                                 # column of the state of fast_dfn
OPTIONS = dict(dV_max=9.0, V_max=6.0, event=True, maxrec=4000, particles="resolved")
PROFILES = dict(tau_c=(1800, 2300, 2800, 3400, 5400, 6300, 7300, 8500, 10500), R_c=(0.7, 1.05, 1.3, 1.5, 1.95, 2.1, 2.3, 2.6),
                E_a=(0.0, 1.3, 4.5, 6.5, 8.5, 10.5, 12.5, 15.0, 19.0),
                f_e=(0.40, 0.45, 0.49, 0.60, 0.66, 0.73, 0.82))


def _load():
    e, T = table("ank2023_processed/charges_electrical.csv"), table("ank2023_processed/charges_can_temperature.csv")
    r = table("ank2023_processed/pulse_resistance.csv")
    d = {}
    for c in (1, 2):
        phase = lambda n: (e["test"] == f"{c}C") & (e["phase"] == n)
        q, s, z = phase("charge"), phase("rest"), phase("discharge")
        t_end = e["time_s"][q][-1]
        w = (T["test"] == f"{c}C") & (T["time_s"] <= t_end + 1800.1)
        d[c] = dict(t=T["time_s"][w], dT=T["dT_mean_K"][w], Q=e["charge_Ah"][q], V=e["voltage_V"][q],
                    I=float(np.trapezoid(e["current_A"][q], e["time_s"][q]) / t_end),
                    t_rest=e["time_s"][s], V_rest=e["voltage_V"][s],
                    t_dis=e["time_s"][z], Q_dis=e["charge_Ah"][z], V_dis=e["voltage_V"][z], T_dis=e["T_centre_C"][z],
                    dT_start=float(T["dT_start_K"][w][0]))
    return d, r


DATA, PULSES = _load()


def measured_pulse(soc, rate=1.0, direction="discharge", time=0.1):
    w = (PULSES["state_of_charge_pct"] == soc) & (PULSES["C_rate"] == rate) & (PULSES["direction"] == direction)
    return float(PULSES[f"R_{time:g}s_mOhm"][w][0]) if w.any() else np.nan


def model(x, grid="search", isothermal=False):
    """The cell in the holder of Ank et al. with the four parameters x."""
    p = G.params_4680_ank(C_rate=1.0, nx=GRIDS[grid], particle_closure="quartic", isothermal=isothermal)
    an, ca = p.layer(ANODE), p.layer(CATHODE)
    ca.Ds, ca.Eact_Ds = ca.rs ** 2 / x["tau_c"], 1e3 * x["E_a"]
    an.f_e = ca.f_e = x["f_e"]
    return GuWang2D(p, nx_per_layer=GRIDS[grid], ny=1)


def run(m, duration, current, dt_first=0.5, dt_max=30.0, V_min=2.5, **kw):
    """Constant current in A (discharge positive) from the last state of the model."""
    return run_profile(m, [(duration, current / m.p.capacity_Ah)], dt_first=dt_first, dt_max=dt_max, V_min=V_min,
                       u0=getattr(m, "u_final", None), **dict(OPTIONS, **kw))


def discharge_to_empty(m, dt=10.0):
    """C/3 to 2.5 V, then C/20 to 2.5 V in place of the constant-voltage phase. Returns the C/3 capacity."""
    m.u_final = None
    h = run(m, 9500.0, I_C3, dt_max=12.0 * dt)
    Q0 = 0.0
    if h["V"][-1] > 2.5:
        Q0 = h["Q_Ah"][-1]
        h = run(m, 9000.0, I_C3, dt_first=dt, dt_max=dt)
    Q = Q0 + float(np.interp(-2.5, -h["V"][-2:], h["Q_Ah"][-2:]))
    run(m, 3600.0, I_C20)
    return Q


def charge_test(x, c, grid="search", dt=10.0, after=False):
    """The test at rate c: discharge, 1 h rest, charge to 4.2 V, 1800 s rest; with after=True the C/3 discharge.
    The charge starts at the measured temperature of the cell, 0 (1C) or 0.54 K (2C) over that of the chamber."""
    m = model(x, grid)
    I, T0 = DATA[c]["I"], m.p.T0
    m.T_can = T0
    Q_c3 = discharge_to_empty(m, dt)
    run(m, 3600.0, 0.0, dt_max=120.0)
    m.T_can = T0 + DATA[c]["dT_start"]
    m.u_final[:, TEMPERATURE] = m.T_can
    m.p.P_can_ext = I ** 2 * x["R_c"] * 1e-3
    a = run(m, 7200.0 / c, -I, dt_first=0.05, dt_max=dt, V_min=0.0, V_max=4.2)
    m.p.P_can_ext = 0.0
    b = run(m, 1800.0, 0.0, dt_first=0.002, dt_max=4.0 * dt)
    t_end = a["t"][-1]
    r = dict(c=c, I=I, Q_c3=Q_c3, t=np.r_[a["t"], t_end + b["t"]], dT=np.r_[a["Tcan"], b["Tcan"]] - T0,
             dT_roll=np.r_[a["Tavg"], b["Tavg"]] - T0, Q=-a["Q_Ah"], V=a["V"], t_rest=b["t"], V_rest=b["V"],
             Q_end=float(np.interp(4.2, a["V"][-2:], -a["Q_Ah"][-2:])))
    if after:
        m.p.P_can_ext = I_C3 ** 2 * x["R_c"] * 1e-3
        h = run(m, 5 * 3600.0, I_C3)
        r.update(t_dis=h["t"], V_dis=h["V"], Q_dis=h["Q_Ah"], dT_dis=h["Tcan"] - T0)
    return r


def step_resistance(r, time):
    """Resistance at `time` after the end of the charge, mOhm: model or measurement."""
    return 1e3 * (r["V"][-1] - np.interp(time, r["t_rest"], r["V_rest"])) / r["I"]


def compare(r):
    d = DATA[r["c"]]
    Q = np.linspace(0.3, min(r["Q"][-1], d["Q"][-1]), 200)
    return dict(T=np.interp(d["t"], r["t"], r["dT"]) - d["dT"], V=1e3 * (np.interp(Q, r["Q"], r["V"]) - np.interp(Q, d["Q"], d["V"])),
                Q=r["Q_end"] - d["Q"][-1], peak=r["dT"].max() - d["dT"].max(),
                R=np.array([step_resistance(r, t) - step_resistance(d, t) for t in STEP_TIMES]))


def pulse_test(x, grid="search", socs=PULSE_SOC, rates=(1.0,), directions=("discharge",), times=STEP_TIMES):
    """Resistances after current steps at 25 degC in the sequence of the measurement: from the discharged state in
    steps of 10 % at C/3, 1 h of rest, pulses of 10 s from the same state. Returns {(soc, rate, direction, time): mOhm}."""
    m = model(x, grid, isothermal=True)
    discharge_to_empty(m, 20.0)
    run(m, 3600.0, 0.0, dt_max=200.0)
    level, out = 0, {}
    for soc in socs:
        run(m, (soc - level) / 100.0 * 22.10 * 3600.0 / I_STEP, -I_STEP, dt_max=60.0, V_min=1.0)
        level = soc
        V0, state = run(m, 3600.0, 0.0, dt_max=100.0)["V"][-1], m.u_final
        for rate in rates:
            for direction in directions:
                I = I_PULSE * rate * (1.0 if direction == "discharge" else -1.0)
                m.u_final = state
                h = run(m, max(times), I, dt_first=1e-3, dt_max=0.5, V_min=1.0)
                for t in times:
                    out[soc, rate, direction, t] = 1e3 * (V0 - float(np.interp(t, h["t"], h["V"]))) / I
        m.u_final = state
    return out


def residuals(x, grid="search", rates=(1, 2)):
    """Residuals of Equation (12) of the paper; the cost J is the sum of their squares."""
    try:
        parts, steps = [], []
        for c in rates:
            e = compare(charge_test(x, c, grid))
            parts += [e["T"] / SCALE["T"] / np.sqrt(len(e["T"])), e["V"] / SCALE["V"] / np.sqrt(len(e["V"])),
                      [e["Q"] / SCALE["Q"], e["peak"] / SCALE["peak"]]]
            steps.append(e["R"])
        p = [r - measured_pulse(*k) for k, r in pulse_test(x, grid).items()]
        R = np.concatenate([p] + steps)
        return np.concatenate(parts + [R / SCALE["R"] / np.sqrt(len(R))])
    except RuntimeError:                              # the salt is depleted, no solution
        return np.full(sum(len(DATA[c]["t"]) + 202 for c in rates) + 8 + 2 * len(rates), 3.0)


def search(x0, free=tuple(PARAMETERS), coarse=True):
    """Search on a coarse grid, then refinement on the search grid."""
    if coarse:
        x0 = fit(lambda x: residuals(x, "coarse"), x0, free, PARAMETERS, forward=True, tol=1e-3, max_nfev=60)["x"]
    return fit(residuals, x0, free, PARAMETERS, max_nfev=60)


def one_start(i):
    x0 = random_start(PARAMETERS, 900 + i)
    while np.all(residuals(x0) == 3.0):               # draw again where the charge cannot be computed
        i += 1000
        x0 = random_start(PARAMETERS, 900 + i)
    return x0, search(x0)


def one_profile_point(a):
    name, value = a
    return name, value, search(dict(CALIBRATED, **{name: value}), [k for k in PARAMETERS if k != name], coarse=False)


def text(x):
    return "  ".join(f"{k} {x[k]:.4g}" for k in PARAMETERS)


def report(x, grid, name):
    J = float(np.sum(residuals(x) ** 2))
    print(f"{text(x)}\ncost J = {J:.2f} (search grid)\nerrors on the grid '{grid}':")
    dt = 5.0 if grid == "paper" else 10.0
    R = {c: charge_test(x, c, grid, dt, after=True) for c in (1, 2)}
    for c, r in R.items():
        e, d = compare(r), DATA[c]
        print(f"  {c}C  can temperature {rms(e['T']):.2f} K, peak {r['dT'].max():.1f} (measured {d['dT'].max():.1f}) K, voltage "
              f"{rms(e['V']):.0f} mV, charge {r['Q_end']:.2f} ({d['Q'][-1]:.2f}) Ah, R after 0.1 / 10 s at the end "
              + " / ".join(f"{step_resistance(r, t):.2f} ({step_resistance(d, t):.2f})" for t in STEP_TIMES) + " mOhm")
    rows = []
    for c, r in R.items():
        n = len(r["V"])
        rows += [[f"{c}C", "charge", f"{r['t'][i]:.2f}", f"{r['V'][i]:.5f}", f"{r['Q'][i]:.4f}", f"{r['dT'][i]:.3f}", f"{r['dT_roll'][i]:.3f}"]
                 for i in range(n)]
        rows += [[f"{c}C", "rest", f"{r['t_rest'][i]:.3f}", f"{r['V_rest'][i]:.5f}", "", f"{r['dT'][n + i]:.3f}", f"{r['dT_roll'][n + i]:.3f}"]
                 for i in range(len(r["t_rest"]))]
        rows += [[f"{c}C", "discharge", f"{r['t_dis'][i]:.2f}", f"{r['V_dis'][i]:.5f}", f"{r['Q_dis'][i]:.4f}", f"{r['dT_dis'][i]:.3f}", ""]
                 for i in range(len(r["t_dis"]))]
    write_rows(f"nmc_runs_{name}.csv", ["test", "phase", "time_s", "voltage_V", "charge_Ah", "dT_can_K", "dT_roll_K"], rows)
    print(f"tests on data that were not used:\n  C/3 capacity {R[1]['Q_c3']:.2f} (22.40) Ah")
    for c, r in R.items():
        d = DATA[c]
        i = int(np.argmax(d["V_dis"] <= 2.5005)) or len(d["V_dis"]) - 1
        Q = np.linspace(0.2, min(r["Q_dis"][-1], d["Q_dis"][i]), 400)
        v = np.interp(Q, d["Q_dis"], d["V_dis"])
        e = 1e3 * (np.interp(Q, r["Q_dis"], r["V_dis"]) - v)[v > 3.0]
        t = np.arange(0.0, min(r["t_dis"][-1], d["t_dis"][i]), 30.0)
        eT = np.interp(t, r["t_dis"], r["dT_dis"]) - (np.interp(t, d["t_dis"], d["T_dis"]) - T_CHAMBER)
        s = np.geomspace(0.1, 1790.0, 400)
        eR = 1e3 * (np.interp(s, r["t_rest"], r["V_rest"]) - np.interp(s, d["t_rest"], d["V_rest"]))
        print(f"  after the {c}C charge: rest {rms(eR):.0f} mV; C/3 discharge {rms(e):.0f} mV above 3 V, {rms(eT):.1f} K at the centre")
    P = pulse_test(x, grid, range(10, 100, 10), (0.5, 1.0, 1.5), ("discharge", "charge"))
    used = {(s, 1.0, "discharge", t) for s in PULSE_SOC for t in STEP_TIMES}
    for t in STEP_TIMES:
        e = {k: r - measured_pulse(*k) for k, r in P.items() if k[3] == t}
        a = np.array([v for k, v in e.items() if k in used])
        b = np.array([v for k, v in e.items() if k not in used and np.isfinite(v)])
        print(f"  pulses after {t:g} s: rms {rms(a):.2f} mOhm for the {len(a)} values used, {rms(b):.2f} mOhm for {len(b)} others")


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--set", choices=("calibrated", "transferred"), default="calibrated")
    a.add_argument("--grid", choices=tuple(GRIDS), default="paper")
    a.add_argument("--starts", type=int, default=0)
    a.add_argument("--profiles", action="store_true")
    a = a.parse_args()
    if a.starts:
        rows = []
        with Pool() as pool:
            for x0, r in pool.imap(one_start, range(a.starts)):
                print(f"J {r['J']:8.3f}  {text(r['x'])}   from {text(x0)}", flush=True)
                rows.append([f"{r['J']:.4f}"] + [f"{r['x'][k]:.6g}" for k in PARAMETERS] + [f"{x0[k]:.6g}" for k in PARAMETERS])
        write_rows("nmc_starts.csv", ["J", *PARAMETERS, *(f"start_{k}" for k in PARAMETERS)], rows)
    elif a.profiles:
        best = search(CALIBRATED, coarse=False)
        e = [compare(charge_test(best["x"], c)) for c in (1, 2)]
        n = sum(effective_number(q["T"]) + effective_number(q["V"]) + 2.0 for q in e) + 6.0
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
        write_rows("nmc_profiles.csv", ["profile", "value", "J", *PARAMETERS], rows)
    else:
        report(CALIBRATED if a.set == "calibrated" else TRANSFERRED, a.grid, a.set)


if __name__ == "__main__":
    main()
