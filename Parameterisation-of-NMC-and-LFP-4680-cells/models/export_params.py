"""Export both parameter sets in formats other people's code can read.

    python models/export_params.py                # write data/parameters/, then verify
    python models/export_params.py --no-verify    # write only

WHY THIS EXISTS
---------------
A parameter set released as Python modules is released to people who will run
our Python. That is not reuse, it is distribution. The modules stay -- they
carry the provenance, and the provenance is the paper's contribution -- but
the numbers also have to leave the repository in a form that a reader can
load into their own model without reading our code at all.

Three formats, because they answer three different questions.

  BPX JSON        "give me this cell in PyBaMM."  Battery Parameter eXchange
                  is the Faraday Institution's interchange standard, and
                  pybamm.ParameterValues.create_from_bpx reads it directly.
                  One line and the cell is running in somebody else's model.

  parameters CSV  "what are the numbers?"  A flat table, SI, one row per
                  parameter, with the provenance tag and its reason. Opens in
                  a spreadsheet. This is the only one of the three that
                  carries WHERE EACH NUMBER CAME FROM, which is the thing BPX
                  has no field for and the thing this work is actually about.

  parameters JSON the same records, for code that would rather not parse CSV.

WHAT BPX CANNOT CARRY, AND WHY THAT IS NOT A CRITICISM
------------------------------------------------------
BPX describes a DFN cell. It has no field for a provenance tag, none for the
closure checks, and none for the wound-cell thermal network -- the collector
disks, the plastic insulator, the can wall and the two end conductances that
produce the axial gradient this work is about. So the BPX files are the
electrochemical core and the lumped thermal properties, and they are complete
for what BPX is for. The rest is in the CSV and in the modules, and the BPX
header says so rather than leaving a reader to discover it.

THE LICENCE POSITION, WHICH IS NOT THE SAME FOR THE TWO FILES
-------------------------------------------------------------
The NMC file is CC BY 4.0. Its geometry is ours, its potentials are derived
from the raw data of Ank et al. (2023, CC BY 4.0), and the rest of its
electrochemistry is transferred from Chen et al. (2020), a published paper
whose parameter values are facts and which PyBaMM itself ships.

The LFP file is NOT. Its electrochemistry is transferred from About:Energy's
BPX parameterisation of an LFP/graphite 18650, which is CC-BY-SA 4.0. Our
position throughout has been that individual values are facts while their
file is a work, and the modules therefore transcribe values with [L] tags and
do not redistribute the file. Assembling those values back into a BPX file is
a different act, and pretending otherwise would be convenient rather than
honest: what comes out is close enough to their work in kind that share-alike
should be respected. So the LFP BPX file is offered under CC-BY-SA 4.0, with
attribution in its header, while every other artefact in the release stays
CC BY 4.0. A reader who wants the LFP geometry alone, unencumbered, has it in
the CSV, which contains no About:Energy material.

This is a judgement, not a legal opinion, and it is deliberately the
conservative one. It costs us nothing -- nobody is harmed by a share-alike
interchange file -- and the alternative costs an argument with the source of
half the parameter set.
"""

from __future__ import annotations

import argparse
import csv
import json
import os

import numpy as np

import housestyle as HS

F = 96485.33212     # as PyBaMM and byd4680_params._k_to_mref
DEST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "parameters")
Q_NMC_C3 = 22.46    # Ah, C/3 discharge of the calibrated NMC set to 2.5 V (measured 22.40)


# ---------------------------------------------------------------------------
#  BPX ASSEMBLY
# ---------------------------------------------------------------------------
def _thin(fn, tol=1e-4, n=8001):
    """[D] Smallest set of points of a potential whose linear interpolation
    stays within `tol` volts of the function, over the stoichiometry 0 to 1."""
    x = np.linspace(0.0, 1.0, n)
    y = np.asarray(fn(x), float)
    keep, i = [0], 0
    while i < n - 1:
        lo, hi = i + 1, n - 1
        while lo < hi:
            m = (lo + hi + 1) // 2
            e = np.abs(np.interp(x[i:m + 1], x[[i, m]], y[[i, m]]) - y[i:m + 1])
            lo, hi = (m, hi) if e.max() <= tol else (lo, m - 1)
        keep.append(lo)
        i = lo
    return x[keep], y[keep]


def _electrode(layer, table, window, k_bpx):
    """[D] One electrode block, CGS layer -> BPX's SI names.

    `table` is the open-circuit potential as points (x, y) for linear
    interpolation, `window` the stoichiometries at 0 and 100 %. The one
    conversion worth stating: BPX's reaction rate constant is not our m_ref.
    BPX normalises its concentrations, so m_ref = k F / (cs_max sqrt(ce0));
    going out we invert it. verify_exports() checks the round trip against
    PyBaMM's own exchange-current function.
    """
    x, y = table
    a_s = 3.0 * layer.eps_s_explicit / (layer.rs * 1e-2)            # m^-1
    return {
        "Minimum stoichiometry": round(float(min(window)), 7),
        "Maximum stoichiometry": round(float(max(window)), 7),
        "Maximum concentration [mol.m-3]": float(layer.cs_max * 1e6),
        "Particle radius [m]": float(layer.rs * 1e-2),
        "Surface area per unit volume [m-1]": float(a_s),
        "Diffusivity [m2.s-1]": float(layer.Ds * 1e-4),
        "Diffusivity activation energy [J.mol-1]": float(layer.Eact_Ds),
        "OCP [V]": {"x": [round(float(v), 6) for v in x],
                    "y": [round(float(v), 6) for v in y]},
        "Entropic change coefficient [V.K-1]": float(layer.dUdT),
        "Reaction rate constant [mol.m-2.s-1]": float(k_bpx),
        "Reaction rate constant activation energy [J.mol-1]": float(layer.Eact_i0),
        "Thickness [m]": float(layer.L * 1e-2),
        "Porosity": float(layer.eps_e),
        # Bruggeman relation times the factor f_e of the set
        "Transport efficiency": float(layer.eps_e ** 1.5 * layer.f_e),
        # EFFECTIVE solid conductivity. The solver uses sigma_eff =
        # eps_s * sigma (Gu & Wang Eq. 21), and PyBaMM's BPX import applies no
        # electrode Bruggeman factor, so exporting sigma itself gave PyBaMM
        # users a more conductive electrode than ours (8 mV at the end of a
        # 10 s 2C pulse on the NMC cell). Fixed 27 Sep 2026.
        "Conductivity [S.m-1]": float(layer.sigma_eff * 1e2),
    }


# Nyman et al. (2008), in BPX's own variable convention (x is c_e in mol/m^3).
# These are not a re-fit: evaluated at 1000 mol/m^3 they give 0.9487 S/m and
# 1.7694e-10 m^2/s, which are the numbers gw4680's own correlations return, so
# the exported file and the solver share one electrolyte.
NYMAN_KAPPA = ("0.1297 * (x / 1000) ** 3 - 2.51 * (x / 1000) ** 1.5 "
               "+ 3.329 * (x / 1000)")
NYMAN_DE = ("8.794e-11 * (x / 1000) ** 2 - 3.972e-10 * (x / 1000) "
            "+ 4.862e-10")


def _stack_thermal(p):
    """[D] Jelly-roll density and specific heat, as a thickness-weighted
    average over the repeating unit.

    Computed from the layer stack rather than from a roll volume, because the
    two Params objects do not both carry roll geometry and because the stack
    average is the quantity BPX's lumped thermal model actually wants. The
    layer rho and cp are already phase-consistent -- solid and imbibed
    electrolyte counted once each -- so this is a second average over an
    already-averaged quantity and nothing is double-counted.
    """
    tot_L = sum(x.L for x in p.layers)
    mass = sum(x.rho * x.L for x in p.layers)                # g/cm^2 of stack
    heat = sum(x.rho * x.cp * x.L for x in p.layers)
    return mass / tot_L * 1e3, heat / mass * 1e3             # kg/m^3, J/kg/K


def _common(p, cell_mass_g, can_od_cm, can_h_cm, capacity_ah, thermal):
    """[D] The Cell and State blocks, which are geometry and not chemistry."""
    r, h = can_od_cm / 2.0, can_h_cm
    volume = np.pi * r ** 2 * h * 1e-6                     # m^3
    ext_area = (2 * np.pi * r * h + 2 * np.pi * r ** 2) * 1e-4
    rho, cp = thermal
    cell = {
        # The wound roll opened out: BPX wants one electrode pair of a given
        # area, and the solver's own model depth already counts both coated
        # faces, so the area is the winding length times that depth.
        "Electrode area [m2]": float(p.H * p.depth * 1e-4),
        "Number of electrode pairs connected in parallel to make a cell": 1,
        "Lower voltage cut-off [V]": float(p.V_cut),
        "Upper voltage cut-off [V]": 4.2 if p.V_cut > 2.2 else 3.65,
        "Nominal cell capacity [A.h]": round(float(capacity_ah), 3),
        "Reference temperature [K]": 298.15,
        # Jelly-roll averages, not whole-cell: the can and the hardware are a
        # separate thermal network in this work and BPX has no field for it.
        "Density [kg.m-3]": round(float(rho), 1),
        "Specific heat capacity [J.K-1.kg-1]": round(float(cp), 1),
        "External surface area [m2]": round(float(ext_area), 6),
        "Volume [m3]": float(f"{volume:.6g}"),
    }
    state = {
        "Initial conditions": {
            "Initial state-of-charge": 1.0,
            "Initial temperature [K]": 298.15,
            "Initial electrolyte concentration [mol.m-3]": float(p.ce0 * 1e6),
        },
        "Thermal environment": {
            "Ambient temperature [K]": 298.15,
            "Heat transfer coefficient [W.m-2.K-1]": float(p.h_can * 1e4),
        },
    }
    return cell, state


def _file(p, cell, state, header, negative, positive, separator):
    return {
        "Header": header,
        "State": state,
        "Parameterisation": {
            "Cell": cell,
            "Electrolyte": {
                "Cation transference number": float(p.t_plus),
                "Conductivity [S.m-1]": NYMAN_KAPPA,
                "Diffusivity [m2.s-1]": NYMAN_DE,
                "Conductivity activation energy [J.mol-1]": float(p.Eact_kap),
                "Diffusivity activation energy [J.mol-1]": float(p.Eact_De),
            },
            "Negative electrode": negative,
            "Positive electrode": positive,
            "Separator": {
                "Thickness [m]": float(separator.L * 1e-2),
                "Porosity": float(separator.eps_e),
                "Transport efficiency": float(separator.eps_e ** 1.5),
            },
        },
    }


def bpx_nmc():
    """[D] The NMC 4680 as BPX. CC BY 4.0."""
    import gw4680 as G
    import parts4680 as PT
    import stack4680 as S4

    p = G.params_4680(C_rate=1.0)
    L = {x.name: x for x in p.layers}
    an, ca = L["anode"], L["cathode"]
    cell, state = _common(p, S4.closure()["measured"], PT.CAN_OD, PT.CAN_H,
                          Q_NMC_C3, _stack_thermal(p))
    header = {
        "BPX": "1.0.0",
        "Title": "Tesla NMC811/graphite 4680 cylindrical cell",
        "Description":
            "Parameter set for the tabless 4680 cell of Ank et al. (2023, "
            "doi:10.1149/1945-7111/ad14d0), version 1.3. Geometry: teardown "
            "of Ank et al. and Battery Design. Electrode potentials: measured "
            "by Ank et al. on electrodes of this cell type in a three-"
            "electrode cell at C/43 (raw data, doi:10.14459/2023mp1725661, "
            "CC BY 4.0), mean of charge and discharge, extended outside the "
            "measured range (Supplementary Section S5 of the paper). "
            "Electrode capacities and stoichiometry windows: fit of the C/20 "
            "charge and discharge of the tested cell. Diffusivities, "
            "conductivities and particle radii: Chen et al. (2020, "
            "doi:10.1149/1945-7111/ab9050), except for the calibrated values. "
            "Rate constants (exchange current densities of 1.0 and 2.5 A/m2 at "
            "half lithiation and 25 degC), their activation energies and the "
            "conductivity of the cathode: O'Regan et al. (2022, "
            "doi:10.1016/j.electacta.2022.140700). "
            "Electrolyte: Nyman et al. (2008, "
            "doi:10.1016/j.electacta.2008.04.023). CALIBRATED on the 1C and "
            "2C charges and on resistances after current steps of Ank et al., "
            "with 95 % intervals: diffusion time of the cathode r_s^2/D_s = "
            f"{G.TAU_C_POS:.0f} s (2800 to 6900), its activation energy "
            f"{G.EACT_DS_POS_CAL / 1e3:.1f} kJ/mol (0 to 10), "
            "transport efficiency of both electrodes = Bruggeman x "
            f"{G.F_E:.3f} (0.48 to 0.59). Not in this file, because BPX has no "
            f"field for them: series resistance {1e3 * p.R_series:.3f} mOhm "
            "(0.5 mOhm hardware, the rest foils), contact heat of the test "
            f"holder {1e3 * G.R_CONTACT_ANK:.2f} mOhm (heat only), thermal "
            "balance of the wound cell. The entropic coefficients are averages "
            "over the working window of O'Regan et al. (2022); the solver of the "
            "paper uses them as functions of the stoichiometry. The set was "
            "calibrated with particles resolved in the radial direction. Valid "
            "for this cell, from 23 to about 70 degC and up to 2C. VERSIONS: "
            "1.3 (29 Dec 2026) measured potentials, windows from the C/20 "
            "curves, calibration on the raw data with intervals. 1.2 (1 Oct "
            "2026) potentials of Chen et al., calibration on digitised can "
            "temperatures. 1.1 (27 Sep 2026) effective solid conductivity "
            "eps_s*sigma instead of sigma. Licence: CC BY 4.0.",
        "References":
            "Ank et al. 2023; Chen et al. 2020; Nyman et al. 2008; O'Regan et "
            "al. 2022; About:Energy LFP/graphite BPX (scale of the anode "
            "stoichiometry).",
        "Model": "DFN",
    }
    return _file(p, cell, state, header,
                 _electrode(an, (G._THETA, G._U_NEG), (an.theta_min, an.theta0),
                            _mref_to_k(an, p)),
                 _electrode(ca, (G._THETA, G._U_POS), (ca.theta0, ca.theta_max),
                            _mref_to_k(ca, p)), L["separator"])


def bpx_lfp():
    """[D] The BYD FC4680 as BPX. CC-BY-SA 4.0 -- see the module docstring."""
    import byd4680_params as B
    import byd_parts as BP
    import byd_stack as BS

    p = B.params_byd4680(C_rate=1.0)
    L = {x.name: x for x in p.layers}
    an, ca = L["anode"], L["cathode"]
    cell, state = _common(p, BS.M_CELL, BP.CAN_OD, BP.CAN_H, BS.Q_CELL,
                          _stack_thermal(p))
    header = {
        "BPX": "1.0.0",
        "Title": "BYD FC4680 LFP/graphite 4680 cylindrical cell",
        "Description":
            "Parameter set for the BYD FC4680, version 1.3. Geometry and "
            "inventory: teardown of Liu et al. (2025, "
            "doi:10.1149/1945-7111/ae1e33); cathode porosity, can wall and "
            "separator thickness from the mass, the capacity and the winding "
            "of the cell. Electrochemistry: About:Energy BPX parameterisation "
            "of an LFP/graphite 2 Ah 18650 (github.com/About-Energy-"
            "OpenSource/About-Energy-BPX-Parameterisation, CC-BY-SA 4.0). "
            "Electrolyte: Nyman et al. (2008). CALIBRATED on the 1C and 2C "
            "discharges of cell c1 of this work, with 95 % intervals: cathode "
            "diffusivity = transferred value x 0.73 (0.48 to 1.22), diffusion "
            f"time r_s^2/D_s = {ca.rs ** 2 / ca.Ds:.0f} s, its activation "
            f"energy {ca.Eact_Ds / 1e3:.1f} kJ/mol (4 to 38), and the width "
            f"{B.OCP_DROP_W:.3f} (0.15 to 0.26) of the end-of-lithiation term "
            "-1.4 V ((theta - 1 + w)/w)^4 for theta > 1 - w, which is added "
            "to the cathode potential. The diffusivity is an effective value "
            "for a two-phase material. The set has no hysteresis. Not in this "
            "file, because BPX has no field for them: series resistance "
            f"{1e3 * p.R_series:.3f} mOhm, contact heat (zero in this set), "
            "thermal balance of the wound cell. The heat-transfer coefficient "
            "is that of the bench fixture (hA = 0.334 W/K). Calibrated with "
            "the quartic particle profile. Valid for this cell, from 23 to "
            "about 50 degC and up to 2C. VERSIONS: 1.3 (29 Dec 2026) three "
            "calibrated parameters with intervals, contact heat zero. 1.2 (1 "
            "Oct 2026) six calibrated parameters. 1.1 (27 Sep 2026) effective "
            "solid conductivity eps_s*sigma instead of sigma. Licence: "
            "CC-BY-SA 4.0, because the file contains material of About:Energy.",
        "References":
            "Liu et al. 2025; About:Energy LFP/graphite BPX parameterisation "
            "(CC-BY-SA 4.0); Nyman et al. 2008.",
        "Model": "DFN",
    }
    return _file(p, cell, state, header,
                 _electrode(an, _thin(p.ocp_neg), (an.theta_min, an.theta0),
                            _mref_to_k(an, p)),
                 _electrode(ca, _thin(p.ocp_pos), (ca.theta0, 1.0),
                            _mref_to_k(ca, p)), L["separator"])


def _mref_to_k(layer, p):
    """[D] The inverse of byd4680_params._k_to_mref, for a set that stores
    m_ref rather than a BPX constant. m_ref = k F / (cs_max sqrt(ce0))."""
    m_si = layer.m_ref * 1e-5
    return m_si * (layer.cs_max * 1e6) * (p.ce0 * 1e6) ** 0.5 / F


# ---------------------------------------------------------------------------
#  THE PROVENANCE TABLE, WHICH BPX HAS NO ROOM FOR
# ---------------------------------------------------------------------------
def provenance_records():
    """[D] Every parameter of both cells, in SI, with its tag and its reason."""
    import byd4680_params as B
    import gw4680 as G

    nmc = {(r["group"], r["field"]): r for r in G.parameter_rows()}
    lfp = {(r["group"], r["field"]): r for r in B.parameter_rows()}
    out = []
    for k, a in nmc.items():
        b = lfp[k]
        unit, factor = HS.display_unit(a["field"], a["unit"])
        out.append(dict(
            group=a["group"], parameter=a["field"], symbol=a["symbol"] or "",
            unit=unit,
            nmc_value=None if a["value"] is None else a["value"] * factor,
            nmc_tag=a["tag"], nmc_source=a["note"],
            lfp_value=None if b["value"] is None else b["value"] * factor,
            lfp_tag=b["tag"], lfp_source=b["note"],
            open_issue=b.get("open") or ""))
    for b in B.lithiation_rows():               # rows of the LFP set only
        out.append(dict(
            group=b["group"], parameter=b["field"], symbol=b["symbol"],
            unit=b["unit"], nmc_value=None, nmc_tag="", nmc_source="",
            lfp_value=b["value"], lfp_tag=b["tag"], lfp_source=b["note"],
            open_issue=""))
    return out


def write(dest=DEST, verify=True):
    os.makedirs(dest, exist_ok=True)
    files = []

    for name, obj in (("bpx_nmc4680.json", bpx_nmc()),
                      ("bpx_lfp_fc4680.json", bpx_lfp())):
        path = os.path.join(dest, name)
        with open(path, "w") as fh:
            json.dump(obj, fh, indent=1)
        files.append(path)

    recs = provenance_records()
    path = os.path.join(dest, "parameters_both_cells.csv")
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(recs[0]))
        w.writeheader()
        w.writerows(recs)
    files.append(path)

    import gw4680 as G
    path = os.path.join(dest, "parameters_nmc.csv")
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["section", "parameter", "symbol", "value", "unit",
                    "provenance", "note"])
        for r in G.parameter_rows():
            w.writerow([r["group"], r["field"], r["symbol"] or "", r["value"],
                        r["unit"], r["tag"], r["note"]])
    files.append(path)

    path = os.path.join(dest, "parameters_both_cells.json")
    with open(path, "w") as fh:
        json.dump(recs, fh, indent=1)
    files.append(path)

    for f in files:
        print(f"  wrote {f}  ({os.path.getsize(f) / 1024:.0f} kB)")
    if verify:
        print()
        verify_exports(dest)
    return files


# ---------------------------------------------------------------------------
#  VERIFICATION -- a file that has not been loaded back is not an export
# ---------------------------------------------------------------------------
def verify_exports(dest=DEST):
    """[D] Load both files with PyBaMM and check they describe our cells.

    Writing JSON always succeeds. The question is whether the file, read by
    the tool it was written for, reproduces the numbers the solver holds --
    so the check is done through PyBaMM's parser rather than by re-reading our
    own dictionary, which would only prove that json round-trips.
    """
    try:
        import pybamm
    except ImportError:
        print("  PyBaMM not installed -- export written but NOT verified.")
        return False

    import warnings
    ok = True
    for name, mod, cells in (
            ("bpx_nmc4680.json", "gw4680", ("Negative", "Positive")),
            ("bpx_lfp_fc4680.json", "byd4680_params", ("Negative", "Positive"))):
        path = os.path.join(dest, name)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pv = pybamm.ParameterValues.create_from_bpx(path)
        src = __import__(mod)
        p = (src.params_4680(C_rate=1.0) if mod == "gw4680"
             else src.params_byd4680(C_rate=1.0))
        L = {x.name: x for x in p.layers}
        print(f"  {name}")
        for dom, our in (("Negative", "anode"), ("Positive", "cathode")):
            lay = L[our]
            checks = [
                ("thickness [m]",
                 pv[f"{dom} electrode thickness [m]"], lay.L * 1e-2),
                ("particle radius [m]",
                 pv[f"{dom} particle radius [m]"], lay.rs * 1e-2),
                ("max concentration [mol.m-3]",
                 pv[f"Maximum concentration in {dom.lower()} electrode "
                    f"[mol.m-3]"], lay.cs_max * 1e6),
                ("porosity", pv[f"{dom} electrode porosity"], lay.eps_e),
                ("conductivity [S.m-1]",
                 pv[f"{dom} electrode conductivity [S.m-1]"],
                 lay.sigma_eff * 1e2),        # eps_s * sigma, as the solver
                ("active material fraction",
                 pv[f"{dom} electrode active material volume fraction"],
                 lay.eps_s),
            ]
            for what, got, want in checks:
                rel = abs(got - want) / abs(want) if want else abs(got)
                flag = "ok " if rel < 1e-9 else "FAIL"
                if rel >= 1e-9:
                    ok = False
                    print(f"    {flag} {dom:8s} {what:30s} "
                          f"{got:.6g} vs {want:.6g}")
            # the kinetics round trip, which is the one that was wrong
            fn = pv[f"{dom} electrode exchange-current density [A.m-2]"]
            cs = 0.5 * lay.cs_max * 1e6
            v = fn(p.ce0 * 1e6, cs, lay.cs_max * 1e6, p.T0)
            i0 = float(v.evaluate()) if hasattr(v, "evaluate") else float(v)
            ours = (lay.m_ref * 1e-5) * np.sqrt(
                (p.ce0 * 1e6) * cs * (lay.cs_max * 1e6 - cs))
            rel = abs(i0 - ours) / ours
            ok &= rel < 1e-9
            print(f"    {'ok ' if rel < 1e-9 else 'FAIL'} {dom:8s} "
                  f"{'exchange current i0 [A/m2]':30s} "
                  f"{i0:.6g} vs {ours:.6g}   rel {rel:.1e}")
        cap = pv["Nominal cell capacity [A.h]"]
        print(f"    .. nominal capacity {cap:.3f} A.h")
    print(f"\n  {'ALL EXPORTS VERIFIED' if ok else 'EXPORT VERIFICATION FAILED'}"
          f" against PyBaMM's own parser.")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dest", default=DEST)
    ap.add_argument("--no-verify", action="store_true")
    a = ap.parse_args()
    write(a.dest, not a.no_verify)
