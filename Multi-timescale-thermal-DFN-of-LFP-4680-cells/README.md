# Multi-timescale thermal DFN model of LFP 4680 cells (MT-TDFN)

Model, parameter sets and test data of the paper

> R. Teodorescu, N. A. Weinreich, M. B. Bilgin, W. Prochazka, F. Pichler, *Multi-Timescale Thermal Doyle–Fuller–Newman Model of
> LiFePO₄ 4680 Cells for Dynamic Loads from Milliseconds to Hours*, arXiv:2612.28995 (2026); manuscript for the Journal of The Electrochemical Society.

**Preprint:** [arXiv:2612.28995](https://arxiv.org/abs/2612.28995).

**Cell:** BYD FC4680 LFP/graphite, 15 A h, the cell of the parameterisation paper in this repository
([arXiv:2611.01938](https://arxiv.org/abs/2611.01938)).

## What the model is

The thermal Doyle–Fuller–Newman model (TDFN) of the parameterisation paper, extended by elements for the time scales it does not
cover. All equations are in one table of the paper.

| Time scale | Element | In the parameter file |
|---|---|---|
| below 1 s | double layer at both electrodes and a film at the cathode | `Cdl_pos`, `Cdl_neg`, `film_R_pos`, `film_C_pos`, `k_pos`, `k_neg`, `dRs` |
| 1 s to hours | branch populations of the cathode with ten fixed relaxation times (1 s to 30 000 s); they give the slow relaxation and the hysteresis | `tw_tau`, `tw_a`, `tw_m0`, `tw_kappa`, `tw_beta`, `tw_gamma` |
| end of discharge | shell element | `sh_*`, `rr_*` |
| thermal | roll and can node, heat of the series resistance in the roll | `h`, `series_all_roll` |

The cathode equilibrium potential and its hysteresis are taken from the titration of block C (`model/ocp_gitt.json`).

## Contents

| Folder | Content |
|---|---|
| `model/` | The solver: `gw2d.py` (finite-volume thermal DFN), `gw_mt.py` (the added elements), `mt.py` (builds the model of this cell from a parameter file), `ddfnt.py` (time stepping over a current profile), `simlib.py` (pulse and discharge helpers), and the cell description of the parameterisation paper (`byd4680_params.py`, `byd_parts.py`, `byd_stack.py`, `parts4680.py`, `stack4680.py`, `gw4680.py`) |
| `parameters/` | `mt_tdfn_parameters.json`: the identified set of the paper. `mt_tdfn_without_populations.json`: the same without the branch populations. `tdfn_reference_parameters.json`: the TDFN of the parameterisation paper, used as reference |
| `data/` | Test data of blocks A to D and F (see `data/README.md`) |
| `examples/` | Two scripts that run as they are (below) |
| `paper_scripts/` | Identification, validation and figure scripts as they were used for the paper. They are kept for the record: they contain the paths of the working directory and read intermediate result files, so they do not run without adaptation |

## Running it

Python 3.10 or later with `numpy`, `scipy`, `pandas`, `matplotlib` (`pip install -r requirements.txt`).

```
cd examples
python run_pulse.py                      # 1C discharge pulse of 10 s at 50 % SOC, about 30 s
python run_validation_profile.py 200     # first 200 s of the dynamic profile against the measurement, about 2.5 min
python run_validation_profile.py         # the whole profile of 30 min, about 12 min
```

Output on the reference machine (2 cores):

```
rest voltage before the pulse: 3.3012 V
t =  0.001 s   V = 3.2229 V   (Vrest - V)/I = 5.12 mOhm
t =  1.000 s   V = 3.1910 V   (Vrest - V)/I = 7.21 mOhm
t = 10.000 s   V = 3.1568 V   (Vrest - V)/I = 9.44 mOhm
voltage 60 s after the pulse: 3.2867 V

profile seconds 200   rms 8.7 mV (0.27 % of the mean voltage)   largest 12.7 mV
profile seconds 1800   rms 13.6 mV (0.42 % of the mean voltage)   largest 59.0 mV
```

In your own script:

```python
import sys, json; sys.path.insert(0, 'model')
from mt import build, cr
from ddfnt import run_profile
kw = json.load(open('parameters/mt_tdfn_parameters.json'))
m, A = build(T_amb=24.0, NX=(1, 6, 3, 6, 1), Qrem=7.6, **kw)          # ambient °C, grid, charge removed from full (A h)
h = run_profile(m, [(600.0, cr(m, 15.3)), (1800.0, 1e-9)],            # (duration s, C-rate; positive = discharge)
                dt_first=1e-3, dt_max=30.0, dV_max=0.01, V_min=2.0, V_max=3.8)
print(h['t'][-1], h['V'][-1], h['Tcan'][-1] - 273.15)
```

## Limits

One cell type and one cell; identified at 24 °C; continuous discharge at 2C, which the datasheet does not recommend, is used only
to identify the shell element. The model is one-dimensional through the electrode stack with a two-node thermal model.

## Credits and licence

Remus Teodorescu, AI-VOLT group, AAU Energy, Aalborg University. Laboratory tests: Nicolai A. Weinreich.
Licence: code MIT, data and parameter sets CC BY 4.0 (see `LICENSE` at the repository root).

Contact: ret@energy.aau.dk.
