"""Curves of the Tesla 4680 cell used in the paper, from the raw data of Ank et al. (2023).

    python calibration/prepare_ank2023.py RAW_DIR

RAW_DIR is the folder "Supplementary material" of the data set (mediaTUM, doi:10.14459/2023mp1725661,
CC BY 4.0). Needs pandas. Writes the files of data/ank2023_processed/, which the other scripts of this
folder read, so this step is only necessary to repeat the preparation of the data.
"""
import csv
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "data", "ank2023_processed")
ELECTRICAL = "02_Electrical_characterization"
THERMAL = "03_Thermal_investigation"
FILES = {
    "three-electrode cell": "01_Cell_teardown/05_T-cell_data/T-cell_pOCV_data.txt",
    "cycles": f"{ELECTRICAL}/Capacity_characterization/444-828_536-828_550-828/536-828_Capacity_03_MB_CC6.txt",
    "pulses": f"{ELECTRICAL}/HPPC/186-828_HPPC.txt",
    "cycler 1C": f"{THERMAL}/1C_charge/536-828_1C_charge.txt",
    "camera 1C": f"{THERMAL}/1C_charge/536-828_1C_charge_thermal.txt",
    "cycler 2C": f"{THERMAL}/2C_charge/536-828_2C_charge.txt",
    "camera 2C": f"{THERMAL}/2C_charge/536-828_2C_charge_thermal.txt",
}
CAMERA_START = {1: 6.9, 2: 46.0}                    # s, start of the charge on the clock of the camera
TIMES = (0.02, 0.1, 0.3, 1.0, 3.0, 10.0)            # s, times after a current step


def ampere_hours(t, i):
    return np.r_[0.0, np.cumsum(0.5 * (i[1:] + i[:-1]) * np.diff(t))] / 3600.0


def three_electrode(raw):
    """Potentials of both electrodes against Li/Li+ in the charge and the discharge at C/43."""
    d = pd.read_csv(os.path.join(raw, FILES["three-electrode cell"]), sep="\t", encoding="latin1", decimal=",")
    i, q = d["I/mA"].to_numpy(), d["arealCapacity"].to_numpy()
    u = {"positive": d["Ewe/VReal"].to_numpy(), "negative": d["Ece/VReal"].to_numpy()}
    g = np.linspace(0.0, 1.0, 2001)

    def branch(x, y):
        o = np.argsort(x)
        x, y = x[o], y[o]
        keep = np.r_[True, np.diff(x) > 0.0]
        return np.interp(g, x[keep] / x.max(), y[keep])

    c, e = i > 0.05, i < -0.05                       # charge, discharge
    qc, qd = q[c], q[c].max() - q[e]
    qd = qd - qd.min()
    cols = [branch(x, u[k][s]) for x, s in ((qc, c), (qd, e)) for k in ("positive", "negative")]
    head = ("Three-electrode cell with electrodes of the Tesla 4680 cell, C/43, 25 degC: potentials against Li/Li+ at the "
            f"relative areal charge (0 = discharged). Charge {qc.max():.5f} mAh/cm2, discharge {qd.max():.5f} mAh/cm2.")
    write("three_electrode_c43.csv", head,
          ["relative_charge", "U_positive_charge_V", "U_negative_charge_V", "U_positive_discharge_V", "U_negative_discharge_V"],
          [[f"{x:.4f}"] + [f"{v:.5f}" for v in row] for x, *row in zip(g, *cols)])


def cycles(raw):
    """C/20 charge and discharge and the capacity at C/3 of the cell of the thermal test."""
    names = ["time/s", "Ecell/V", "I/mA", "Ns"]
    d = pd.read_csv(os.path.join(raw, FILES["cycles"]), sep="\t", encoding="latin1", decimal=",", usecols=names)
    step = {}
    for key, ns in (("discharge", 25), ("charge", 27), ("C/3", 29)):
        s = d[d.Ns == ns]
        q = np.abs(ampere_hours(s["time/s"].to_numpy(), s["I/mA"].to_numpy() / 1e3))
        step[key] = (q, s["Ecell/V"].to_numpy())
    g = np.linspace(0.0, 1.0, 1501)
    qc, vc = step["charge"]
    qd, vd = step["discharge"]
    vd = np.interp(g, 1.0 - qd[::-1] / qd[-1], vd[::-1])
    vc = np.interp(g, qc / qc[-1], vc)
    head = (f"C/20 charge and discharge of the cell of the thermal test at the relative charge (0 = 2.5 V, 1 = 4.2 V). "
            f"Charge {qc[-1]:.4f} Ah, discharge {qd[-1]:.4f} Ah, C/3 discharge {step['C/3'][0][-1]:.4f} Ah.")
    write("pocv_c20.csv", head, ["relative_charge", "V_charge_V", "V_discharge_V"],
          [[f"{x:.5f}", f"{a:.5f}", f"{b:.5f}"] for x, a, b in zip(g, vc, vd)])


def charges(raw):
    """Cycler and camera records of the 1C and 2C charges.

    Before the 1C charge the cell was in equilibrium with the chamber (contact sensor 25.01 degC). The reading of
    the camera at that time, 25.13 degC, is the reference for both tests. Before the 2C charge the cell was still
    0.54 K warmer, in both instruments."""
    electrical, camera, chamber = [], [], None
    for c in (1, 2):
        d = pd.read_csv(os.path.join(raw, FILES[f"cycler {c}C"]), sep="\t", encoding="latin1")
        d.columns = ["h", "set", "line", "cmd", "U", "I", "T", "cycle", "state", "u_max", "u_min"]
        t = d.h.to_numpy() * 3600.0
        cmd = d.cmd.to_numpy()
        starts = np.flatnonzero(np.r_[True, cmd[1:] != cmd[:-1]])
        blocks = [(cmd[a], slice(a, b)) for a, b in zip(starts, np.r_[starts[1:], len(cmd)])]
        k = [n for n, (name, _) in enumerate(blocks) if name == "Charge"][0]
        for phase, (name, s) in zip(("charge", "rest", "discharge"), blocks[k:k + 3]):
            ts, i = t[s] - t[s][0], d.I.to_numpy()[s]
            q = np.abs(ampere_hours(ts, i)) if phase != "rest" else np.zeros(len(ts))
            for row in zip(ts, i, d.U.to_numpy()[s], q, d["T"].to_numpy()[s]):
                electrical.append([f"{c}C", phase] + [f"{v:.6g}" for v in row])
        v = pd.read_csv(os.path.join(raw, FILES[f"camera {c}C"]))
        v.columns = ["frame", "clock", "t", "cap", "centre", "bottom"]
        v = v[np.isfinite(v.t)]
        x = v.t.to_numpy() - CAMERA_START[c]
        T = v[["cap", "centre", "bottom"]].to_numpy()
        start = T[x < -1.0].mean(axis=0)
        chamber = start if chamber is None else chamber
        g = np.arange(0.0, x[-1] - 5.0, 10.0)
        lo, hi = np.searchsorted(x, g - 5.0), np.searchsorted(x, g + 5.0)
        total = np.vstack([np.zeros(3), np.cumsum(T, axis=0)])
        T = ((total[hi] - total[lo]) / (hi - lo)[:, None] - chamber).T       # mean over 10 s
        for j, gj in enumerate(g):
            camera.append([f"{c}C", f"{gj:.0f}"] + [f"{a:.4f}" for a in (*T[:, j], T[:, j].mean())]
                          + [f"{(start - chamber).mean():.3f}"])
    write("charges_electrical.csv", "Cycler record of the charges at 1C (22.00 A) and 2C (44.00 A) to 4.2 V, of the "
          "1800 s of rest and of the C/3 discharge that follows. T_centre: contact sensor at the centre of the can.",
          ["test", "phase", "time_s", "current_A", "voltage_V", "charge_Ah", "T_centre_C"], electrical)
    write("charges_can_temperature.csv", "Can temperature from the thermal camera over the chamber temperature, means over 10 s, "
          "time from the start of the charge. Reference: reading of each position at rest before the 1C charge, when the "
          "cell was at the chamber temperature of 25 degC. dT_start: mean before the charge.",
          ["test", "time_s", "dT_cap_K", "dT_centre_K", "dT_bottom_K", "dT_mean_K", "dT_start_K"], camera)


def pulses(raw):
    """Resistance after current steps: 0.5C, 1C, 1.5C, both directions, 10 to 90 % state of charge.

    The state of charge is raised in steps of 10 % (lines 22 and 62 of the test programme). At each level
    six pulses of 10 s follow, each after one hour of rest (lines 27 to 57)."""
    d = pd.read_csv(os.path.join(raw, FILES["pulses"]), sep="\t", encoding="latin1",
                    usecols=["~Time[s]", "Line", "U[V]", "I[A]"])
    d.columns = ["t", "line", "U", "I"]
    t, line, U, I = (d[k].to_numpy() for k in d.columns)
    programme = {27: (0.5, "charge"), 33: (0.5, "discharge"), 39: (1.0, "charge"), 45: (1.0, "discharge"),
                 51: (1.5, "charge"), 57: (1.5, "discharge")}
    starts = np.flatnonzero(np.r_[True, line[1:] != line[:-1]])
    rows, level = [], 0
    for a, b in zip(starts, np.r_[starts[1:], len(t)]):
        if line[a] in (22, 62):
            level += 10
        elif line[a] in programme:
            rate, direction = programme[line[a]]
            current = np.median(np.abs(I[a:b]))
            if abs(current - 22.1 * rate) > 2.0:          # the cell was at the upper voltage limit
                continue
            k = a + np.argmax(np.abs(I[a:b]) > 0.9 * current)
            u0, x = U[a - 1], t[k:b] - t[k]
            r = np.abs(U[k:b] - u0) / current * 1e3
            rows.append([level, rate, direction, f"{u0:.4f}"]
                        + [f"{np.interp(s, x, r):.4f}" if x[-1] >= 0.98 * s else "" for s in TIMES])
    write("pulse_resistance.csv", "Resistance |V(t) - V(0)|/I in mOhm after the start of a current pulse, 25 degC. "
          "The 1.5C charge pulse at 90 % is left out, because it reached 4.2 V.",
          ["state_of_charge_pct", "C_rate", "direction", "V_start_V"] + [f"R_{s:g}s_mOhm" for s in TIMES], rows)


def write(name, text, header, rows):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w", newline="") as f:
        f.write(f"# {text}\n# Derived from the raw data of Ank et al. (2023), doi:10.14459/2023mp1725661, CC BY 4.0.\n")
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"{name}: {len(rows)} rows")


if __name__ == "__main__":
    for job in (three_electrode, cycles, charges, pulses):
        job(sys.argv[1])
