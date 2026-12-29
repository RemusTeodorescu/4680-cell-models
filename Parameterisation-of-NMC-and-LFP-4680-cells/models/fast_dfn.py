"""Compiled thermal DFN for one row along the winding, used for the calibration.

    from fast_dfn import run_profile
    h = run_profile(model, [(3600.0, 1.0)], V_min=2.0, particles="quartic")

`model` is a gw2d.GuWang2D object with ny = 1. The equations and the discretisation are those of
gw2d.py; on the same grid the two agree within 0.001 K and 0.001 mV. A run takes about 0.1 s.

`particles`
    "quartic"   averaged concentration profile, as gw2d.py (used for the LFP results of the paper)
    "resolved"  diffusion resolved with 36 spherical shells, refined towards the surface
                (used for the NMC results of the paper)

The C source fast_dfn.c is compiled with gcc on first use.
"""
import ctypes
import os
import subprocess

import numpy as np
from scipy.optimize import brentq

from gw2d import ANODE, CATHODE

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE, LIBRARY = os.path.join(HERE, "fast_dfn.c"), os.path.join(HERE, "libfastdfn.so")
NTAB, CE_MAX = 20001, 8.0e-3            # points of the property tables, upper end of the salt tables (mol/cm3)
DBL = ctypes.POINTER(ctypes.c_double)


def _load():
    if not os.path.exists(LIBRARY) or os.path.getmtime(LIBRARY) < os.path.getmtime(SOURCE):
        tmp = f"{LIBRARY}.{os.getpid()}"
        subprocess.check_call(["gcc", "-O3", "-march=native", "-fno-math-errno", "-shared", "-fPIC",
                               "-o", tmp, SOURCE, "-lm"])
        os.replace(tmp, LIBRARY)
    lib = ctypes.CDLL(LIBRARY)
    lib.run.restype = ctypes.c_int
    lib.set_ftab.argtypes = [DBL, ctypes.c_int]
    return lib


LIB = _load()


def _ptr(a):
    return a.ctypes.data_as(DBL)


def shell_faces(n=36, outer=4.0e-4):
    """Relative radii of the faces of n shells; the outermost shell has the thickness `outer`, and the
    thickness grows geometrically towards the centre."""
    q = brentq(lambda q: outer * (q ** n - 1.0) / (q - 1.0) - 1.0, 1.0001, 2.0)
    w = outer * q ** np.arange(n)
    x = np.r_[0.0, np.cumsum(w[::-1])]
    return x / x[-1]


def _tables(m):
    """Potentials, entropic coefficients and electrolyte properties on uniform grids."""
    p = m.p
    th = np.clip(np.linspace(0.0, 1.0, NTAB), 1e-6, 1.0 - 1e-6)
    ce = np.linspace(0.0, CE_MAX, NTAB)
    one = np.ones(NTAB)
    dn = p.dUdT_neg_fn(th) if p.dUdT_neg_fn is not None else p.layer(ANODE).dUdT
    dp = p.dUdT_pos_fn(th) if p.dUdT_pos_fn is not None else p.layer(CATHODE).dUdT
    cols = (p.U_neg(th), p.U_pos(th), dn, dp, p.kappa_of(ce), p.De_of(ce))
    return np.ascontiguousarray(np.concatenate([np.asarray(c, float) * one for c in cols]))


def _pack(m):
    """Arrays of the model in the order of the enumerations of fast_dfn.c."""
    p, g = m.p, m.m
    assert g.ny == 1 and m.quartic, "one row along the winding and the quartic closure are required"
    nx = g.nx
    row = lambda a: np.broadcast_to(np.asarray(a, float), (1, nx))[0] * np.ones(nx)
    can = getattr(m, "can_node", False)
    c = np.column_stack([
        row(g.V), row(g.DX), row(m.eps_e), row(m.eps_s), row(m.a_s), row(m.l_se), row(m.cs_max),
        row(m.alpha_a), row(m.alpha_c), row(m.Ds_ref), row(m.Eact_Ds), row(m.k_react), row(m.Eact_i0),
        row(m.rho_cp), row(m.G_phis_dir), row(m.A_tab_pos), row(m.G_bcT),
        row(m.w_can) if can else np.zeros(nx), np.zeros(nx) if m.P_ext is None else row(m.P_ext),
        row(m.f_e), g.mask_e * 1.0, g.mask_p * 1.0, g.mask_s * 1.0, (g.region == ANODE) * 1.0])
    face = np.unique(np.asarray(g.Ax, float))
    assert face.size == 1
    rate, p.C_rate = p.C_rate, 1.0
    i_tab, i_cell = p.I_tab, p.I_cell
    p.C_rate = rate
    s = np.array([
        face[0], p.ce0, p.t_plus, p.dlnf_dlnce, p.Eact_De, p.Eact_kap, p.kin_reg,
        0.0 if p.heat_ocp == "surface" else 1.0, 1.0 if p.isothermal else 0.0, p.T0, p.Ta,
        m.G_int if can else 0.0, m.hA_can if can else 0.0, p.two_node_C_can if can else 0.0,
        p.P_can_ext, p.R_heat_only, p.R_series, p.series_R_roll, 1.0 if p.series_heat else 0.0,
        i_tab, i_cell, m.scale["cs"], m._Vref, m._jscale, m._csescale, float(m.rho_cp.mean()),
        m.DPHI_MAX, m.DT_MAX_IT, m.DC_FRAC, m.GROWTH_MAX, CE_MAX], float)
    return (np.ascontiguousarray(c), s, np.ascontiguousarray(m.GxT[0], float),
            np.ascontiguousarray(m.Gxs[0], float))


def run_profile(m, profile, dt_first=0.05, dt_max=5.0, dV_max=0.01, V_min=None, V_max=4.25, u0=None,
                particles="quartic", event=False, maxrec=60000, shells=36):
    """Run the model through `profile`, a list of (duration in s, C-rate) with discharge positive.

    The run ends when the voltage leaves [V_min, V_max]; with event=True the last step is adjusted to
    the limit. `u0` continues from the state m.u_final of an earlier run (with the same `particles`).
    Returns a dictionary with t (s), I (A), V (V), Q_Ah, Tavg and Tcan (K) and q_tot (W).
    """
    p = m.p
    V_min = p.V_cut if V_min is None else V_min
    dur = np.array([float(a) for a, _ in profile])
    rate = np.array([float(b) for _, b in profile])
    ns = {"quartic": 0, "resolved": shells}[particles]
    faces = shell_faces(ns) if ns else np.zeros(1)
    if u0 is None:
        p.C_rate = rate[0] if rate[0] != 0 else 1e-9
        s = m.unpack(m.initial_state())
        y = np.ascontiguousarray(np.column_stack([s[k][0] for k in ("ce", "cs", "cse", "qs", "phie", "phis", "T")]))
        cp, T_can = np.repeat(y[:, 1:2], max(ns, 1), axis=1), p.T0
    else:
        u0 = np.asarray(u0, float)
        y = np.ascontiguousarray(u0[:, :7].copy())
        cp = u0[:, 7:].copy() if u0.shape[1] == 7 + ns and ns else np.repeat(y[:, 1:2], max(ns, 1), axis=1)
        T_can = getattr(m, "T_can", p.T0)
    cp = np.ascontiguousarray(cp)
    if getattr(m, "_tables", None) is None:
        m._tables = _tables(m)
    c, s, g_t, g_s = _pack(m)
    rec = np.empty((maxrec, 8))
    T = ctypes.c_double(float(T_can))
    ctl = np.array([dt_first, dt_max, dV_max, V_min, V_max, 1.0 if event else 0.0])
    n = LIB.run(m.m.nx, _ptr(c), _ptr(s), _ptr(g_t), _ptr(g_s), NTAB, _ptr(m._tables), len(dur), _ptr(dur),
                _ptr(rate), _ptr(ctl), _ptr(y), ctypes.byref(T), maxrec, _ptr(rec), None, ns, _ptr(faces),
                _ptr(cp))
    if n < 0:
        raise RuntimeError(f"time step collapsed (code {n})")
    rec = rec[:n]
    m.u_final = np.hstack([y, cp]) if ns else y
    m.T_can, p.C_rate = T.value, float(rate[-1])
    names = ("t", "C_rate", "V", "Tavg", "Tmax", "q_tot", "Q_Ah", "Tcan")
    h = {k: rec[:, i].copy() for i, k in enumerate(names)}
    h["I"] = h["C_rate"] * s[20]
    return h
