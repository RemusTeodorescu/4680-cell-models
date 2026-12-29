"""Constant-current discharge of either 4680 cell with the thermal DFN (TDFN) of the paper.

    python examples/run_discharge.py lfp 1           # BYD FC4680, 1C, bench conditions
    python examples/run_discharge.py nmc 2           # Tesla 4680 (NMC811), 2C
    python examples/run_discharge.py nmc 2 --fast    # compiled solver (needs gcc), resolved particles

Writes discharge_<cell>_<C>C.csv (time, current, voltage, roll and can temperature).
Model: reaction heat at the open-circuit potential of the particle-mean concentration, two-node (roll
and can) thermal balance. Particles: quartic profile, or resolved with --fast for the NMC cell.
LFP: fixture of the bench test in data/bench (hA = 0.334 W/K, heat capacity of the cell 273 J/K,
effective ambient 23.2 degC), cut-off 2.0 V.
NMC: test holder of Ank et al. (2023) without its contact heat (hA = 0.186 W/K, ambient 25 degC),
cut-off 2.5 V.
"""
import argparse
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "models"))

import byd4680_params as B          # noqa: E402
import gw4680 as G                  # noqa: E402
from gw2d import GuWang2D           # noqa: E402

NX = (1, 10, 4, 10, 1)              # control volumes: Cu, anode, separator, cathode, Al


def lfp_model():
    return GuWang2D(B.params_byd4680_bench(nx=NX), nx_per_layer=NX, ny=1), 2.0


def nmc_model():
    return GuWang2D(G.params_4680_ank(nx=NX, particle_closure="quartic"), nx_per_layer=NX, ny=1), 2.5


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("cell", choices=("lfp", "nmc"), nargs="?", default="lfp")
    a.add_argument("C", type=float, nargs="?", default=1.0)
    a.add_argument("--fast", action="store_true")
    a = a.parse_args()
    m, V_cut = (lfp_model if a.cell == "lfp" else nmc_model)()
    options = {}
    if a.fast:
        from fast_dfn import run_profile
        options = dict(event=True, particles="resolved" if a.cell == "nmc" else "quartic")
    else:
        from ddfnt import run_profile
    h = run_profile(m, [(1.3 * 3600.0 / a.C, a.C)], dt_first=0.05, dt_max=20.0, dV_max=0.005, V_min=V_cut, V_max=5.0, **options)
    out = f"discharge_{a.cell}_{a.C:g}C.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time_s", "current_A", "voltage_V", "T_roll_C", "T_can_C", "charge_Ah"])
        for i in range(len(h["t"])):
            w.writerow([f"{h['t'][i]:.2f}", f"{h['I'][i]:.4f}", f"{h['V'][i]:.5f}",
                        f"{h['Tavg'][i] - 273.15:.3f}", f"{h['Tcan'][i] - 273.15:.3f}",
                        f"{h['Q_Ah'][i]:.4f}"])
    print(f"{a.cell.upper()} {a.C:g}C: {h['Q_Ah'][-1]:.2f} Ah to {V_cut} V, roll {h['Tavg'][-1] - 273.15:.1f} degC and can "
          f"{h['Tcan'][-1] - 273.15:.1f} degC at cut-off -> {out}")


if __name__ == "__main__":
    main()
