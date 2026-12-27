# External-resistor tests on a BYD FC4680 LFP cell (cell c4)

Laboratory data of the paper (Section "Experimental validation"). A resistor across the terminals of a cell emulates the electrical
signature of a soft internal short. Measured by N. A. Weinreich, AAU Energy, 19–24 November 2026.

**Set-up.** Cell c4 (BYD FC4680, LFP/graphite, about 15 A h) in a clamp fixture in a chamber at 25 °C; potentiostat with four-wire
connection; one temperature probe on the can. The resistors are connected to the cell terminals with leads and are switched by hand.
The resistor values are nominal; the resistance of the leads was not measured, and the current through the resistor is not recorded
(it is the cell voltage over the resistance). The recorded current is that of the potentiostat only.

| File | Test | Sampling |
|---|---|---|
| `20261119_…_B0_capacity_check_25C_r1` | capacity check before the tests | 1 s and on change |
| `20261120_…_B0_discharge_25C_50pct_r1` | full charge, then 1C discharge of 7.5 A h to 50 % SOC, rest | 1 s and on change |
| `20261120_…_B2_25C_50pct_r1` | first test: at rest at 50 % SOC, 10 Ω, 3 Ω and 1 Ω for 30 min each, at least 1 h of rest between them. Voltage and temperature only | 0.1 s |
| `20261123_…_B3_25C_100pct` | third test: charge to full, rest, dynamic profile (3 × 30 min, currents to ±30 A, 11.4 A h net discharge); done twice, with 3 Ω and then with 10 Ω | 0.1 s in the profile |
| `20261124_…_B4_25C_100pct` | reference for B3: the same sequence without a resistor | 0.1 s in the profile |
| `20261124_…_B5_25C_50pct` | second test: full charge, 1C discharge to 50 % SOC, 74 min of rest, 30 Ω for 2 h, 1 h of rest, 100 Ω for 2 h | 1 s |

**Switching instants** (found from the voltage steps, see `../../analysis`):
- B2, file time: 10 Ω 2574.1–4377.4 s; 3 Ω 8166.9–9980.3 s; 1 Ω 13626.9–15464.0 s.
- B3, file time: 3 Ω closed 14180.5 s, opened 17693.6 s (profile starts at 12375.2 s); 10 Ω closed 34160.0 s, opened 37718.2 s (profile starts at 32350.4 s). In B4 the profile starts at 15657.7 s.
- B5, time after the end of the discharge (file time 13750 s): 30 Ω 4469–11674 s; 100 Ω 15382–22528 s.

**Columns.** `time_s`; `current_mA` (potentiostat, positive = charge); `voltage_V`; `charge_mAh` (net charge since the start);
`charge_in_mAh`, `charge_out_mAh`; `can_temperature_C`. Files are gzip-compressed CSV with a decimal point; the values are those of the
instrument export, rounded to 0.1 ms, 0.1 µV and 0.001 K.

**Not included.** A file named `B1_25C_50pct_r1` in the laboratory folder is identical to the B0 discharge file. The raw instrument
files (`.mpr`) are available on request.

**Licence:** CC BY 4.0. Please cite the paper and this repository.
