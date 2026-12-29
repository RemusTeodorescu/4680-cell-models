# Parameterisation of NMC and LFP 4680 cells for electrochemical and thermal modelling

R. Teodorescu, N. A. Weinreich, M. B. Bilgin, Y. Zhuang, W. Prochazka

Preprint of the submitted version: [arXiv:2611.01938](https://arxiv.org/abs/2611.01938). Submitted to *Frontiers in Batteries and
Electrochemistry* (2026), in revision. The files in this folder are **version 1.3** (29 December 2026) and belong to the revised manuscript.

## Abstract

Large cylindrical 4680 lithium-ion cells are difficult to cool, and their design needs models that couple electrochemistry and
temperature. Complete parameter sets with a documented origin are not available. This work gives such sets for two commercial
4680 cells, a tabless NMC811/graphite cell and a multi-tab LFP/graphite cell. An established Doyle–Fuller–Newman model is
coupled to a thermal balance of the electrode roll and can. The parameters come from teardown, literature and consistency checks
of mass, capacity and winding, and the origin of each value is recorded. Four (NMC) and three (LFP) effective parameters are
calibrated at 1C and 2C with 95 % intervals, and searches from random starting points confirm the result. Voltage, charge and
can temperature were measured in this work for the LFP cell and are taken from published raw data for the NMC cell. The
calibrated models reproduce the mean can temperature within 0.7 and 2.1 K and the voltage within 28 and 38 mV for the LFP cell
(1C and 2C, root-mean-square), within 0.6 and 1.3 K and 6 and 19 mV for the NMC cell, and the charge within 0.25 Ah. On unused
data, the LFP set reproduces the temperature of a second cell equally well, and the NMC set gives pulse resistances with a root-
mean-square error of 9 %. The LFP temperature error at 2C comes mainly from a voltage decline that the model does not describe.
Use outside the tested conditions requires further validation.

| Cell | Chemistry | Geometry from | Electrochemistry from | Calibrated on |
|---|---|---|---|---|
| Tesla 4680 (tabless) | NMC811 / graphite | teardown of Ank et al. (2023) | potentials and capacities: raw data of Ank et al.; kinetics: O'Regan et al. (2022); rest: Chen et al. (2020) | 1C and 2C charges and current steps of Ank et al. |
| BYD FC4680 (multi-tab) | LiFePO₄ / graphite | teardown of Liu et al. (2025) | About:Energy BPX set of an 18650 cell | 1C and 2C discharges of this work |

Every parameter has a tag for its origin: `M` measured, `L` literature, `D` derived, `E` estimated or calibrated.

### Calibrated values of version 1.3, with 95 % intervals

| Cell | Parameter | Value |
|---|---|---|
| NMC | diffusion time of the cathode, r_s²/D_s | 4422 s (2800 to 6900) |
| NMC | activation energy of the cathode diffusivity | 2.5 kJ/mol (0 to 10) |
| NMC | factor on the Bruggeman transport efficiency, both electrodes | 0.541 (0.48 to 0.59) |
| NMC | contact resistance of the test holder, heat only | 1.75 mΩ (1.4 to 2.0) |
| LFP | factor on the transferred cathode diffusivity | 0.73 (0.48 to 1.22) |
| LFP | activation energy of the cathode diffusivity | 22.6 kJ/mol (4 to 38) |
| LFP | width of the end-of-lithiation term of the cathode potential | 0.202 (0.15 to 0.26) |

## Contents

| Folder | What it holds |
|---|---|
| `data/parameters/` | Both parameter sets: Battery Parameter eXchange JSON (`bpx_*.json`, loads directly into PyBaMM), CSV and JSON with tags and sources (`parameters_both_cells.*`, `parameters_nmc.csv`, `parameters_lfp.csv`), the measured potentials of the NMC cell (`potentials_nmc.csv`), the closure checks (`closure_audits.csv`, `quality_audits.csv`) and the same content in three metadata tiers (`metadata_*.csv`, see `README_metadata.txt`) |
| `data/bench/` | Bench tests of the BYD FC4680, cells c1 (in two fixtures), c2 and c3: 1C and 2C discharges to 2.0 V with rests; voltage, current and three can temperatures |
| `data/ank2023_processed/` | Curves of the Tesla 4680 from the raw data of Ank et al. (2023): electrode potentials, C/20 cycles, charges at 1C and 2C with can temperatures, resistances after current steps |
| `data/ank2023_digitised/` | Values read from the figures of Ank et al. (2023), used in version 1.2 |
| `data/calibration/` | Results and logs of the calibrations: searches, profiles of the cost, variants, model runs |
| `calibration/` | The scripts of the calibration: preparation of the NMC data, electrode potentials and capacities, calibration of both cells |
| `models/` | The thermal DFN: finite-volume solver (`gw2d.py`, `ddfnt.py`), its compiled version for one row along the winding (`fast_dfn.py`, `fast_dfn.c`), the parameter sets (`gw4680.py` NMC, `byd4680_params.py` LFP) with geometry and closure modules, and the export (`export_params.py`, `bdg.py`) |
| `examples/` | `run_discharge.py`: a constant-current discharge of either cell; `compare_pybamm.py`: both sets in PyBaMM against this solver |

## Quick start

Run from this folder (Python 3.10+, `pip install -r requirements.txt`; the compiled solver needs `gcc`):

```bash
python examples/run_discharge.py lfp 1           # BYD FC4680, 1C, bench fixture
python examples/run_discharge.py nmc 2 --fast    # Tesla 4680, 2C, compiled solver
python calibration/calibrate_nmc.py              # cost and errors of the NMC set, and the tests on unused data
python calibration/calibrate_lfp.py              # the same for the LFP set
```

A run takes about 40 s with the reference solver and well below 1 s with the compiled one. The two calibration scripts print the errors
given in the paper in about 10 s. With `--starts 20` they repeat the searches from random starting points and with `--profiles` the
intervals (minutes to about 20 minutes, depending on the number of processors).

Or load a parameter set into PyBaMM:

```python
import pybamm
params = pybamm.ParameterValues.create_from_bpx("data/parameters/bpx_lfp_fc4680.json")
```

The BPX format has no field for the series resistance, the contact heat of the test holder and the thermal balance of the wound cell.
Their values are in the header of each file and in the tables.

## Range of use

The sets are valid for these cells, near room temperature and up to 2C. The LFP set has no hysteresis between charge and discharge. At
rates above 1C the NMC set should be used with a thermal model: at a constant 25 °C the salt in the cathode is depleted early in a 2C
discharge. The calibrated values are effective values of this model. Several of them are correlated, so they should be used together.

## Versions

- **1.3** (29 Dec 2026, revised paper). NMC: potentials measured on the electrodes of this cell, capacities and windows from the C/20
  curves, kinetics of O'Regan et al. (2022), calibration of four parameters on the raw data of Ank et al., resolved particles. LFP:
  three calibrated parameters instead of six, contact heat in the energy balance of the fixture. Both: least squares from random
  starting points with 95 % intervals.
- 1.2 (1 Oct 2026, submitted paper). Calibration on digitised can temperatures (NMC) and on the bench test (LFP).
- 1.1 (27 Sep 2026). Effective solid conductivity ε_s·σ in the BPX files instead of σ.

Version 1.2 is in the history of this repository (commit `33942ac` and earlier).

## Licence

Code (`models/`, `calibration/`, `examples/`): MIT. Data and parameter sets: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), except
`data/parameters/bpx_lfp_fc4680.json`, which is CC BY-SA 4.0 because its electrochemistry is transferred
from About:Energy's BPX parameterisation (see `data/parameters/LICENCE-bpx-lfp.md`).
The curves of Ank et al. are derived from their CC BY 4.0 article and data set; please also cite their work.
