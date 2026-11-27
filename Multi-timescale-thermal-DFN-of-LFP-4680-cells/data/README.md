# Test data of the MT-TDFN paper

Cell: BYD FC4680 LFP/graphite, 15 A h nominal (cell c1 of the parameterisation paper); 15.11 A h at 1C to 2.0 V in this test.
Set-up: one channel of a Biologic HCP-1005 potentiostat (100 A), clamp fixture in a chamber at 25 °C (the cell settled at 24.0 °C),
one PT100 probe on the middle of the can. Charging: 1C to 3.65 V, held until C/20.

| File | Block | Content |
|---|---|---|
| `FC4680_block_A.csv.gz` | A | Pulses of 10 s at 0.5C, 1C and 2C in discharge and charge, each with 10 min of rest, at 90, 70, 51, 27 and 8 % SOC; at 51 % also a 60 s 1C and a 30 s 2C discharge pulse with 20 min of rest |
| `FC4680_block_B.csv.gz` | B | Three relaxations of 3 h: after a 1C and a 2C discharge to 2.0 V from full, and after 30 min of 1C discharge from full |
| `FC4680_block_C.csv.gz` | C | Titration (GITT) at about C/10: ten steps of 1 h with 1 h of rest in discharge, nine steps and a final step to 3.65 V in charge |
| `FC4680_block_D.csv.gz` | D | Dynamic profile of 30 min in 1 s steps from 80 % SOC (peaks of about ±2C, mean 0.5C discharge), then 1 h of rest. Not used in any identification step |
| `FC4680_block_D_validation_profile.csv` | D | The current of the profile, one value per second (A, negative = discharge) |
| `FC4680_block_F.csv.gz` | F | At 90, 70, 50, 30 and 10 % SOC: square waves of ±0.5C at 1, 10 and 100 Hz for 60 s each, and 60 s 1C pulses with a ±0.5C, 10 Hz ripple, in discharge and in charge |
| `FC4680_block_F_EIS_xxSOC.csv` | F | Galvanostatic impedance from 10 kHz to 10 mHz at the five states of charge, amplitude about 0.1 A |

Columns of the time series: `time_s`, `current_A` (negative = discharge), `voltage_V`, `charge_Ah` (from the start of the file; not in block F),
`can_temperature_C`. Columns of the impedance files: `frequency_Hz`, `Re_Z_Ohm`, `minus_Im_Z_Ohm`, `voltage_V`, `can_temperature_C`.

Sampling: 1 ms during pulses and the profile; in the rests 1 ms for the first 5 s (block A: 10 s), starting 45 to 50 ms after the current
step, then 1 s. The files are the instrument exports converted to comma-separated text; no filtering or resampling was applied.

Laboratory tests: Nicolai A. Weinreich. Licence: CC BY 4.0.
