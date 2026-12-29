# Results and logs of the calibrations

`v1.3/` (29 Dec 2026, revised paper): nonlinear least squares from random starting points, made with the
scripts in `calibration/`. The errors are model minus measurement.

| File | Content |
|---|---|
| `nmc_starts.csv`, `lfp_starts.csv` | 20 searches from random starting points: start, result and cost |
| `nmc_profiles.csv`, `lfp_profiles.csv` | profiles of the cost, from which the 95 % intervals follow |
| `nmc_variants.csv`, `lfp_variants.csv` | calibrations with other weights, on one rate, on other data and with other model choices, with their errors |
| `nmc_runs_calibrated.csv`, `nmc_runs_transferred.csv` | Tesla 4680: voltage and temperatures of the model in the two tests, on the grid of the paper |
| `lfp_runs_calibrated.csv` | BYD FC4680: voltage and can temperature of the model in the three tests, on the grid of the paper |

`lfp/` and `nmc/` belong to version 1.2 (1 Oct 2026, submitted paper): logs and final runs of a Nelder-Mead
minimisation with other parameters and, for the NMC cell, other data. They are kept for the record.

`lfp/` (BYD FC4680, against cell c1 in `data/bench/`):
- `opt_log.csv`, `opt3_log.csv`, `opt7_log.csv`, `opt8_log.csv`, `opt9_log.csv`: optimisation logs, one row per
  evaluation (parameters, cost and its terms); `opt9` is the final search and `opt9_result.json` its result;
- `c2_b1r.json`, `c2_b2r.json`: transferred set at the measured ambient, hA and heat capacity, 1C and 2C;
- `c2_o9_44_1C.json`, `c2_o9_44_2C.json`: calibrated set, 1C and 2C (time series of voltage and temperatures).

`nmc/` (Tesla 4680, against `data/ank2023_digitised/`):
- `opt1_log.csv`: optimisation log over the cathode diffusion time, contact resistance, activation energy and
  anode stoichiometry window;
- `cn_final_1C.json`, `cn_final_2C.json`: calibrated set, 1C and 2C CC charges.
  Calibrated values: tau_c 8031 s, R_c 0.94 mOhm, E_a(D_s) 11.0 kJ/mol, anode theta0 0.700.

Licence CC BY 4.0.
