# Bench tests of the BYD FC4680 LFP/graphite cells

Thermal tests at AAU Energy, Aalborg University (Nicolai A. Weinreich). 1C and 2C discharges to 2.0 V in a chamber at
25 °C, with voltage, current and three can temperatures.

| File | Cell and set-up | Use in the paper |
|---|---|---|
| `fc4680_c1_1C_2C.csv` | c1 | calibration |
| `fc4680_c3_1C_2C.csv.gz` | c3, second cell, same set-up | test |
| `fc4680_c1_fixture2_1C_2C.csv.gz` | c1 in another fixture (test with the infrared camera), about 25 % lower heat transfer | test |
| `fc4680_c2_1C_2C.csv.gz` | c2, same set-up as c1 | voltage and charge only: the three sensors read inconsistent temperatures, 14.8 to 24.3 K at the same peak |

Columns: `step_index`, `step_type`, `test_time_s`, `time_in_step_s`, `current_A` (positive = charge),
`voltage_V`, `step_capacity_Ah`, `step_energy_Wh`, `T1_C`, `T2_C`, `T3_C`. The file headers state the
protocol, the fixture and the sampling.

Steps of c1: (1) CCCV charge C/3 to 3.65 V, CV to C/20; (2) rest 2 h; (3) CC discharge 1C, 15.29 A, to 2.0 V;
(4) rest 1 h; (5) CCCV charge; (6) rest 2 h; (7) CC discharge 2C, 30.59 A, to 2.0 V; (8) rest 1 h. The other files
start with a rest of 1 h, so their step numbers are higher by one.
10 Hz in the discharges and the rests that follow; 1 Hz otherwise. Chamber held at 25 °C by fans; cell c1 settles at 23.2 °C.
Three type-T thermocouples glued with epoxy to the can: T1 1 mm from the positive end, T2 at
mid-height, T3 1 mm from the negative end.

The dynamic profile that the paper uses as a further test of cell c1 is in the branch
[`Multi-timescale-thermal-DFN-of-LFP-4680-cells`](https://github.com/RemusTeodorescu/4680-cell-models/tree/Multi-timescale-thermal-DFN-of-LFP-4680-cells/Multi-timescale-thermal-DFN-of-LFP-4680-cells/data)
(`FC4680_block_D.csv.gz`).

Licence CC BY 4.0.
