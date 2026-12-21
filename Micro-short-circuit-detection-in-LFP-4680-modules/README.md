# Soft short-circuit detection in LFP 4680 modules (paper 2.1): laboratory data

Laboratory data and their analysis for the paper

> R. Teodorescu, N. A. Weinreich, M. B. Bilgin, W. Prochazka, G. Simon, *Advanced BMS with soft short-circuit detection using a
> sensorless multi-timescale thermal DFN model and a GRU detector*, arXiv:2612.29564 (2026). Submitted to Future Batteries.

**Preprint:** [arXiv:2612.29564](https://arxiv.org/abs/2612.29564)

**Cell:** BYD FC4680 LFP, the cell of the companion papers in this repository. Geometry from the teardown by Liu et al. (2025).

![BYD FC4680, exploded](figures/fig_byd_exploded.png)

## Contents

| Folder | Content |
|---|---|
| `lab_data/resistor_tests/` | Measured data: external resistors of 1 to 100 Ω on one cell, at rest and under a dynamic load profile (see its README) |
| `analysis/` | Analysis of the resistor tests, and the MT-TDFN cell model run on them |

**Cell model.** The multi-timescale thermal DFN model (MT-TDFN) used in the paper is released with its own paper,
[arXiv:2612.28995](https://arxiv.org/abs/2612.28995), in the branch
[`Multi-timescale-thermal-DFN-of-LFP-4680-cells`](https://github.com/RemusTeodorescu/4680-cell-models/tree/Multi-timescale-thermal-DFN-of-LFP-4680-cells).

**Not included.** The three-dimensional cell and module models, the detector and the firmware for the evaluation board are not
public.

## Analysis

| File | Content |
|---|---|
| `data.py`, `load2.py` | Readers for the measurement files |
| `rt_load.py` | First test (10, 3, 1 Ω at rest): switching instants, voltage steps, noise |
| `meas2.py` | Second and third test (30 and 100 Ω at rest; 3 and 10 Ω under the dynamic profile against the reference run): voltage drops, alignment of the runs; results in `meas2.json` |
| `run_rt.py`, `run_b5.py`, `run_prof.py` | MT-TDFN model on the tests, without refit; outputs `rt_model.json` and `b5_model.json` |

```
cd analysis
python rt_load.py          # first test
python meas2.py            # second and third test
MTTDFN_DIR=/path/to/mt-tdfn/model python run_rt.py   # MT-TDFN on the first test (needs the MT-TDFN branch)
```

A cell loaded with a resistor R carries the current that each cell of a 9p group carries when one of its cells has a short of R/9, so
the measured cell voltage corresponds to the voltage of a group with a short of one ninth of the resistance.

## Credits and licence

Remus Teodorescu, AI-VOLT group, AAU Energy, Aalborg University. Laboratory tests: Nicolai A. Weinreich.

Licence: code MIT, figures and data CC BY 4.0 (see `LICENSE` at the repository root).

Contact: ret@energy.aau.dk.
