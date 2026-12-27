# Soft short-circuit detection in LFP 4680 modules

Models, detector and laboratory data of the paper

> R. Teodorescu, N. A. Weinreich, M. B. Bilgin, W. Prochazka, G. Simon, *Advanced BMS with soft short-circuit detection using a
> sensorless multi-timescale thermal DFN model and a GRU detector*, arXiv:2612.29564 (2026). Manuscript for Future Batteries.

**Preprint:** [arXiv:2612.29564](https://arxiv.org/abs/2612.29564). Its data statement lists fewer items; the cell and module models and
the detector were added here after it was posted.

**Cell:** BYD FC4680 LFP, the cell of the companion papers in this repository. Geometry from the teardown by Liu et al. (2025).

![BYD FC4680, exploded](figures/fig_byd_exploded.png)

## Contents

| Folder | Content |
|---|---|
| `cell_twin/` | Three-dimensional thermal model of the cell with the electrode sheet, soft shorts at any position, response and fingerprint libraries; module simulator, training data generator and detector training |
| `module_twin/` | Battery pack twin in the browser (23s9p module of 207 cells) with the trained detector; detector weights |
| `lab_data/resistor_tests/` | Measured data: external resistors of 1 to 100 Ω on one cell, at rest and under a dynamic load profile |
| `analysis/` | Analysis of the resistor tests and the detector on the measured responses |
| `figures/` | Figures of the models |

**Not included.** The implementation of the detector on a microcontroller, and the tests of it.

## Models: the two twins

### 1. Cell twin (`cell_twin/`): 3-D thermal model with the electrode sheet

| File | Content |
|---|---|
| `geom3d.py` | Geometry and mesh: spiral map s ↔ (r, θ), tabs at their measured radii, collector and insulator disks, mandrel, can; anisotropic stack conductivity from the layer stack |
| `thermal3d.py` | Finite-volume model on (r, θ, z), backward Euler, AMG-preconditioned CG. Verification, soft-short study, uniform heat with and without a foam cap |
| `sheet.py` | Unrolled electrode sheet (s, z): Al and Cu foil potentials, current to the real tabs, a local model at every node, coupled to the 3-D grid. Internal shorts by position, type (anode–cathode, Al–anode, Cu–cathode, Al–Cu) and side |
| `mtlocal.py` | MT-TDFN columns (arXiv:2612.28995) as the local model of the sheet: one column per patch, isothermal at the local temperature |
| `run_mt.py` | Coupled sheet + MT-TDFN + 3-D runs at 2C, with and without a short |
| `patch_study.py` | Locally refined patch at the short: convergence, footprint, 1 s and 10 s pulses |
| `library.py` | Unit-short response library (6 radii × 5 heights + tab angle), used by the module twin |
| `fingerprint.py` | Electrical fingerprint of a short by position: two-port impedances Z_th, Z_tr of the electrode sheet, DC to 1 kHz |
| `module_sim.py` | Fast 23s9p module simulator (batched); the same equations run in the browser twin |
| `gen_data.py` | Training, validation and test scenarios (the generated data are not stored here) for the short detector |
| `train_det.py` | Observer and GRU detector, data and physics loss (JAX); evaluation and export to the twin |
| `train_mr.py` | The detector of the paper: one two-rate GRU (1 s and 10 s clocks); results on the 512 test scenarios in `out/det_eval_mr.json` |
| `figs.py`, `figs2.py` | Figures from `out/` |
| `fig_byd_exploded.py`, `fig_module_23s9p.py` | Drawings |

**Running it:**

```
cd cell_twin
pip install -r requirements.txt
python thermal3d.py verify     # analytic cylinder and energy balance, ~1 min
python thermal3d.py short      # soft-short study with mesh convergence, ~40 min on 2 cores
python thermal3d.py uniform    # foam-cap predictions, ~10 min
python sheet.py                # coupled sheet + 3-D runs, ~7 min
python patch_study.py          # refined patch at the short, ~30 min
python library.py              # response library, ~30 min
MTTDFN_DIR=/path/to/Multi-timescale-thermal-DFN-of-LFP-4680-cells python run_mt.py   # needs the MT-TDFN code, ~1 h
python figs.py; python figs2.py
```

The reference results are in `cell_twin/out/`.

**Local model:** `sheet.py` has a Thévenin placeholder (LFP-like OCV with an area-specific resistance). `mtlocal.py` replaces it by the multi-timescale thermal DFN model of the companion paper (MT-TDFN) through the same three calls: `linearize`, `advance`, `heat`. Its particle populations and hysteresis are switched off in these runs.

**MT-TDFN code:** it is published with its own paper, [arXiv:2612.28995](https://arxiv.org/abs/2612.28995), in the branch
[`Multi-timescale-thermal-DFN-of-LFP-4680-cells`](https://github.com/RemusTeodorescu/4680-cell-models/tree/Multi-timescale-thermal-DFN-of-LFP-4680-cells/Multi-timescale-thermal-DFN-of-LFP-4680-cells).
Set `MTTDFN_DIR` to the folder of the same name in that branch.

### 2. Module twins

**3-D module twin with the short detector** (`module_twin/module_twin_3d.html`, [open in the browser](https://htmlpreview.github.io/?https://github.com/RemusTeodorescu/4680-cell-models/blob/main/Micro-short-circuit-detection-in-LFP-4680-modules/module_twin/module_twin_3d.html)).
- The 23s9p module in 3-D: drag to rotate, click a cell to place a soft short, click a shorted cell to open it.
- The trained detector watches only the BMS signals (group voltages, current; at cell level, a per-cell impedance temperature) and raises a red alarm on the group or cell it suspects.
- Rebuild with `python build_twin3d.py` after retraining (`train_det.py export`).

**2-D module twin** (`module_twin/module_twin.html`)

A 23s9p module of 207 cells, about a quarter of a 92s9p 4680 pack, with 2 NTCs at the coolant inlet and outlet. Each cell is drawn in the colour of its surface temperature.

- Click a cell to place a soft short. Choose its resistance, radius, height, type, footprint (0.25–4 mm) and duration (1 s to permanent) first.
- The twin shows the temperature field, the two NTC readings and the voltage deviation of every series group.
- The hottest point inside each shorted cell comes from the cell twin: the short's power history convolved with the unit response of the library, scaled for the footprint. `patch_twin.py` rebuilds the twin from `cell_twin/out/`.
- Shorts above 4 W are flagged as beyond soft-short scope, and hotspots above 130 °C as separator melting, where the linear model is no longer valid.
- It is a single HTML file and runs in any browser.

![23s9p module](figures/fig_module_23s9p.png)

## Laboratory data and its analysis

`lab_data/resistor_tests/` holds the six measurement files with a description of the tests (see its README). In `analysis/`:

| File | Content |
|---|---|
| `data.py` | Reader for the measurement files |
| `rt_load.py`, `emu.py` | First test (10, 3, 1 Ω at rest): switching instants, steps, noise; detector on the measured response as one group of a parked module |
| `meas2.py` | Second and third test (30 and 100 Ω at rest; 3 and 10 Ω under the dynamic profile against the reference run): drops, alignment of the runs |
| `emu2.py`, `emu2b.py` | Detector on these responses, at rest and under load; the same shorts with the equivalent-circuit cell of the module twin |
| `detector.py` | Python port of the detector of `module_twin/detector.js` |
| `run_rt.py`, `run_b5.py`, `run_prof.py` | MT-TDFN model on the tests, without refit; need the MT-TDFN code (`MTTDFN_DIR`, see above). Their outputs are `rt_model.json` and `b5_model.json` |
| `detector_results.json`, `meas2.json` | Results as used in the paper (20 noise realisations per case) |
| `test_set_results/` | Detector on the 512 test scenarios (`cell_twin/gen_data.py 8 test`), as in the paper: `test_set_float.json` (found shares, delays, resistance estimates, false alarms; the same rows as `cell_twin/out/det_eval_mr.json`) and `cell_monitor_errors.json` (the same with larger noise and drift of the cell monitor) |

```
cd analysis
python rt_load.py          # first test
python emu.py 20           # detector on the first test, ~5 min
python meas2.py            # second and third test
python emu2.py 20          # detector at rest and under load, ~5 min
python emu2b.py            # the same shorts with the cell of the twin
```

A cell loaded with a resistor R carries the current that each cell of a 9p group carries when one of its cells has a short of R/9, so
the measured cell voltage is taken as the voltage of a group with a short of one ninth of the resistance. The other 22 groups are at
rest or carry the voltage of the reference run.

## Credits and licence

Remus Teodorescu, AI-VOLT group, AAU Energy, Aalborg University. Laboratory tests: Nicolai A. Weinreich.

Licence: code MIT, figures and data CC BY 4.0 (see `LICENSE` at the repository root).

Contact: ret@energy.aau.dk.
