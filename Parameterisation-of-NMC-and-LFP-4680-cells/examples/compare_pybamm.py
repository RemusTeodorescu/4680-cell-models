"""Load both parameter files in PyBaMM and compare its DFN with the solver of this repository.

    python examples/compare_pybamm.py          # needs pybamm (tested with 26.11)

Isothermal at 25 degC: 1C and 2C charges of the NMC cell from 5 % state of charge, and 1C and 2C discharges
of the LFP cell. The voltage drop at the series resistance, for which the BPX format has no field, is
taken out of the voltage of this solver.
"""
import os
import sys
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "models"))
warnings.filterwarnings("ignore")

import pybamm                                       # noqa: E402

import byd4680_params as B                          # noqa: E402
import gw4680 as G                                  # noqa: E402
from fast_dfn import run_profile                    # noqa: E402
from gw2d import ANODE, CATHODE, GuWang2D           # noqa: E402

pybamm.set_logging_level("ERROR")
PARAMETERS = os.path.join(HERE, "..", "data", "parameters")
GRID = (1, 20, 8, 20, 1)


def with_pybamm(file, current, soc, duration, low, high):
    p = pybamm.ParameterValues.create_from_bpx(os.path.join(PARAMETERS, file), target_soc=soc)
    p.update({"Current function [A]": current, "Lower voltage cut-off [V]": low, "Upper voltage cut-off [V]": high})
    m = pybamm.lithium_ion.DFN({"thermal": "isothermal"})
    fine = pybamm.MeshGenerator(pybamm.Exponential1DSubMesh, {"side": "right", "stretch": 3.0})
    s = pybamm.Simulation(m, parameter_values=p, var_pts={"x_n": 20, "x_s": 8, "x_p": 20, "r_n": 60, "r_p": 60},
                          submesh_types=dict(m.default_submesh_types, **{"negative particle": fine, "positive particle": fine}),
                          solver=pybamm.IDAKLUSolver(rtol=1e-6, atol=1e-6))
    r = s.solve(np.r_[0.0, np.geomspace(0.01, 10.0, 40), np.arange(15.0, duration, 5.0)])
    return np.abs(r["Discharge capacity [A.h]"].entries), r["Terminal voltage [V]"].entries


def with_this_solver(p, current, duration, low, high, particles):
    m = GuWang2D(p, nx_per_layer=GRID, ny=1)
    h = run_profile(m, [(duration, current / p.capacity_Ah)], dt_first=1e-3, dt_max=5.0, dV_max=0.005, V_min=low, V_max=high,
                    event=True, particles=particles)
    return np.abs(h["Q_Ah"]), h["V"] + current * p.R_series


def compare(name, a, b, start):
    q = np.linspace(start, min(a[0][-1], b[0][-1]), 400)
    e = 1e3 * (np.interp(q, *a) - np.interp(q, *b))
    print(f"{name}: rms {np.sqrt(np.mean(e ** 2)):.1f} mV, largest difference {np.abs(e).max():.1f} mV at {q[np.abs(e).argmax()]:.1f} Ah")


def main():
    for c, current in ((1, 22.0), (2, 44.0)):
        p = G.params_4680(C_rate=1.0, particle_closure="quartic", isothermal=True)
        an, ca = p.layer(ANODE), p.layer(CATHODE)
        an.theta0 = an.theta_min + 0.05 * (an.theta0 - an.theta_min)
        ca.theta0 = ca.theta_max - 0.05 * (ca.theta_max - ca.theta0)
        compare(f"NMC charge {c}C", with_pybamm("bpx_nmc4680.json", -current, 0.05, 7000.0 / c, 1.5, 4.6),
                with_this_solver(p, -current, 7000.0 / c, 2.5, 4.2, "resolved"), 0.05)
    for c, current in ((1, 15.293), (2, 30.593)):
        p = B.params_byd4680(C_rate=1.0, particle_closure="quartic", isothermal=True)
        compare(f"LFP discharge {c}C", with_pybamm("bpx_lfp_fc4680.json", current, 1.0, 4300.0 / c, 2.0, 4.5),
                with_this_solver(p, current, 4300.0 / c, 2.0, 5.0, "quartic"), 0.1)


if __name__ == "__main__":
    main()
