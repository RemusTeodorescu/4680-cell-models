# CALB 50 Ah ageing dataset: fast charging with constant current and with current pulses

Cleaned ageing data of **29 prismatic lithium-ion cells (CALB L148N50B, NMC/graphite, 50 Ah)** cycled at AAU Energy, Aalborg University, between December 2022 and February 2025, within the Villum Investigator project Smart Battery (no. 222860). All cells were fast charged with a programmed mean current of 100 A (2C); the recorded mean was 79 to 100 A (Section 1). They differ in **how** they were charged: with constant current, or with current pulses of 0.1 to 5 Hz and 50 to 90 % duty. Each cell was discharged with a WLTP drive cycle.

- **Group 1** (C3 to C9, added on 28 December 2026): 35 °C chamber, no reference tests; capacity from the fast charge of every cycle. Two cells (C7, C8) were run to a rapid loss of capacity.
- **Groups 2 and 3** (C17 to C34): 20 and 25 °C chamber. **Group 4** (C12 to C15): cell at rest about 31 °C. C12 to C15, C33 and C34 were added on 28 December 2026. In groups 2 to 4, every 50 or 100 cycles, a reference test measured the capacity, full 0.5C charge and discharge curves and pulse resistances at five states of charge.

The data come with every step of the test history, the fast charge of every ageing cycle, flags for a channel fault that affected many discharges, and the code that builds the dataset from the cycler exports.

![Charge of the seven cells of group 1](results/capacity_group1.png)

*Group 1: charge of the fast charge at 2C, corrected for unrecorded time (Section 5), median of five cycles. The step of C5 at cycles 1,376 to 1,454 is explained in Section 5.*

![Capacity of the 16 cells](results/capacity_16cells.png)

*Groups 2 and 3: capacity (full 0.5C charge) against ageing cycles. Filled markers: clean reference test. Open markers: the discharges of this test were removed because of the channel fault; the charge is kept. C27 ends at cycle 500: its later reference charges are removed (Section 5, second cleaning step).*

![Charge of C12 to C15, C33 and C34](results/capacity_C12_C15_C33_C34.png)

*C12 to C15 (group 4), C33 and C34 (group 3): charge of the fast charge (line) and of the full 0.5C charge (markers).*

---

## 1. The cells and their charging

**Group 1** (no reference tests; capacity at 2C and 35 °C, not comparable with the 0.5C values below)

| Cell | Fast charge | Drive cycle | Ageing cycles | Charge of the fast charge first → last (Ah) | Discharge valid |
|---|---|---|---|---|---|
| C3 | constant current 100 A | WLTP | 2,115 | 43.1 → 37.3 | all |
| C4 | constant current 100 A | WLTPBP | 1,958 | 41.9 → 36.4 | to cycle 1,920 |
| C5 | constant current 100 A | WLTPBP | 2,001 | 42.4 → 36.0 | to cycle 1,245 |
| C6 | pulses 200 A, 1 Hz | WLTP | 1,956 | 43.5 → 36.0 | all |
| C7 | pulses 200 A, 1 Hz | WLTP | 2,845 | 42.6 → 9.5 | all but 1 cycle |
| C8 | pulses 200 A, 1 Hz | WLTPBP | 2,468 | 43.6 → 9.8 | all but 14 cycles |
| C9 | pulses 200 A, 1 Hz | WLTPBP | 2,040 | 42.8 → 35.9 | to cycle 1,707 |

WLTPBP is the WLTP drive cycle with a 1 Hz bypass of 0.5 s. Pulses are 0.5 s on, 0.5 s off up to 4.3 V, followed by 100 A constant current to 4.3 V. Started 9 December 2022. In some file names of the raw export C7 is called CC_WLTPBP; the records show 200 A pulses.

**Groups 2 to 4**

| Cell | Group | Fast charge | Pulse shape (measured) | Reference tests | ... with valid discharges and pulse tests | Capacity first → last (Ah) | Ageing cycles |
|---|---|---|---|---|---|---|---|
| C17 | 2 | constant current 100 A | – | 18 | 18 | 44.5 → 36.8 | 1,710 |
| C18 | 2 | constant current 100 A | – | 10 | 10 | 45.8 → 31.9 | 934 |
| C19 | 2 | pulses 200 A, 1 Hz | 0.5 s on, 0.5 s off | 14 | 12 | 46.4 → 47.1 | 1,401 |
| C20 | 2 | pulses 200 A, 1 Hz | 0.5 s on, 0.5 s off | 16 | 8 | 46.6 → 37.4 | 1,502 |
| C21 | 2 | pulses 200 A, 0.1 Hz | 5 s on, 5 s off | 14 | 7 | 46.1 → 45.7 | 1,399 |
| C22 | 2 | pulses 200 A, 0.1 Hz | 5 s on, 5 s off | 11 | 5 | 46.3 → 34.1 | 1,001 |
| C23 | 2 | pulses 200 A, 5 Hz | 0.1 s on, 0.1 s off | 31 | 6 | 45.9 → 45.0 | 3,006 |
| C24 | 2 | pulses 200 A, 5 Hz | 0.1 s on, 0.1 s off | 37 | 8 | 46.3 → 43.5 | 3,698 |
| C25 | 3 | pulses 125 A, 0.1 Hz | 8 s on, 2 s off | 51 | 39 | 50.1 → 21.8 | 2,500 |
| C26 | 3 | pulses 125 A, 0.1 Hz | 8 s on, 2 s off | 43 | 0 | 49.9 → 34.1 | 2,200 |
| C27 | 3 | pulses 125 A, 2 Hz | 0.4 s on, 0.1 s off | 39 | 11 | 49.3 → 47.8 (last valid, cycle 500) | 1,955 |
| C28 | 3 | pulses 125 A, 2 Hz | 0.4 s on, 0.1 s off | 35 | 35 | 49.0 → 45.2 | 2,959 |
| C29 | 3 | pulses 125 A, 1 Hz | 0.8 s on, 0.2 s off | 67 | 42 | 49.7 → 37.2 | 3,323 |
| C30 | 3 | pulses 125 A, 1 Hz | 0.8 s on, 0.2 s off | 63 | 10 | 49.6 → 42.2 | 3,129 |
| C31 | 3 | pulses 111 A, 0.1 Hz | 9 s on, 1 s off | 36 | 0 | 49.7 → 37.4 | 1,758 |
| C32 | 3 | pulses 111 A, 0.1 Hz | 9 s on, 1 s off | 52 | 14 | 49.7 → 27.1 | 2,596 |

| C33 | 3 | pulses 111 A, 1 Hz | 0.9 s on, 0.1 s off | 46 | 1 | 50.4 → 32.1 | 2,289 |
| C34 | 3 | pulses 111 A, 1 Hz | 0.9 s on, 0.1 s off | 43 | 0 | 51.8 → 37.6 | 2,149 |
| C12 | 4 | pulses 143 A, 0.1 Hz | 7 s on, 3 s off | 46 | 17 | 51.6 → 20.4 | 2,250 |
| C13 | 4 | pulses 143 A, 1 Hz | 0.7 s on, 0.3 s off | 42 | 0 | 51.7 → 19.3 | 2,054 |
| C14 | 4 | pulses 143 A, 0.1 Hz | 7 s on, 3 s off | 40 | 0 | 51.5 → 40.9 | 2,000 |
| C15 | 4 | pulses 143 A, 1 Hz | 0.7 s on, 0.3 s off | 40 | 0 | 50.8 → 36.1 | 1,994 |
- **Pairs.** The cells come in pairs with the same charging; the two cells of a pair have their pulse tests at odd (10, 30, 50, 70, 90 %) and even (20, 40, 60, 80, 100 %) states of charge.
- **Group 2** (C17 to C24): pulses of 200 A with 50 % duty (programmed mean 100 A), started 27 September 2023, reference test every 100 ageing cycles.
- **Group 3** (C25 to C34): pulses of 125 A at 80 % duty or 111 A at 90 % duty (programmed mean 100 A), started 12 January 2024 (C34: 17 January), reference test every 50 ageing cycles.
- **Group 4** (C12 to C15): pulses of 143 A at 70 % duty (programmed mean 100 A), started 18 April 2024, reference test every 50 ageing cycles. These cells, C33 and C34 are not in the written test plan; charging and pulse shape are taken from the records and the program of the cycler.
- **Recorded mean current of the fast charge** (counted charge divided by time, median over the cycles; the counted charge has errors of several per cent for the pulsed cells, see Section 5): group 1 100 A after correction for unrecorded time; groups 2 and 3: 100 A for constant current and for 200 A pulses at 0.1 Hz; 99 A for 125 A and 111 A pulses at 0.1 Hz; 96 A for 200 A at 1 Hz; 91 A for 125 A at 1 Hz; 84 A for 125 A at 2 Hz; 79 to 80 A for 200 A at 5 Hz. The faster the pulses, the lower the recorded mean current, so pulse frequency and charging rate are not independent in these tests.
- **Pulse shapes** were measured from the 0.1 s records (`cells.csv`). For C27/C28 and C31/C32 they differ from the written test plan, which gave 0.2 Hz and 2 Hz; the measured values are used here.
- **Precondition tests** (September 2023, 25 °C) of the new cells C17 to C24 are included.

## 2. Test conditions

**Cell:** CALB L148N50B, prismatic, NMC/graphite, 50 Ah nominal; voltage window 2.8 to 4.3 V. New cells gave 49.1 to 49.7 Ah at 0.5C and 25 °C.

**Temperature.** The cells sat in thermal chambers; cell surface temperature was measured with a thermocouple and is given in every record (`T_cell`).

| | Stated chamber temperature | Measured cell temperature at rest |
|---|---|---|
| Group 1 | 35 °C | no rests; 36 to 41 °C at the lowest point of a cycle, 43 to 54 °C mean of the fast charge, 47 to 59 °C at the highest point (62 and 66 °C during the rapid loss of C7 and C8) |
| Group 2 | 20 °C | about 5 °C at the first test, rising to 20 °C after about 300 cycles (October 2023); C23 and C24 about 30 °C from April to October 2024 |
| Group 3 | 25 °C | 20 to 21 °C throughout; C33 and C34 19 to 26 °C until early April 2024, then 28 to 35 °C |
| Group 4 | not stated | 29 to 36 °C, falling to 26 to 30 °C from October 2024 |

Use the measured temperature, not the stated one. Tests more than 3 °C from the stated temperature carry `temperature_flag = true` (all group 3 tests).

**Ageing cycle of group 1:** fast charge to 4.3 V; discharge at 100 A for 5 min; drive cycle (two hours, peaks of 200 A); discharge at 100 A to 2.8 V. Repeated without rests, about nine cycles per day.

**Ageing cycle of groups 2 to 4** (repeated between reference tests):
1. at the start of each block: discharge at 100 A to 2.8 V;
2. fast charge to 4.3 V: constant 100 A, or current pulses followed by 100 A constant current;
3. discharge at 100 A for 5 min;
4. WLTP drive cycle (scaled, peaks of 200 A) until 2.8 V;
5. discharge at 100 A to 2.8 V.

**Reference test:**
1. rest 2 h;
2. discharge to 2.8 V: at 1C (50 A) in group 2, at 0.5C (25 A) in groups 3 and 4;
3. full cycles at 0.5C (three in group 2, two in groups 3 and 4): charge at 25 A to 4.3 V, constant voltage until 2.5 A; discharge at 25 A to 2.8 V;
4. at each of five states of charge (reached with 25 A charge steps from empty): rest 1 h, discharge pulse 50 A for 10 s, rest 1 min, charge pulse 50 A for 10 s, rest 3 min.

**Cycler:** groups 2 to 4 Neware; all groups one record every 0.1 s (time stamps of group 1 in full seconds). Times are local time (Denmark).

## 3. Files

```
calb50-ageing-dataset/
├── data/
│   ├── cells.csv                  one row per cell: charging, pulse shape, temperatures, counts  ← start here
│   ├── reference_tests.csv        one row per reference test: capacity, temperature, flags       ← capacity labels
│   ├── ageing_cycles.csv          one row per ageing cycle: charge, discharge, temperature, faults
│   ├── removed_periods.csv        faulty cycler steps removed in the first cleaning, when and why
│   ├── removed_faulty_records.csv values removed in the second cleaning, when and why
│   ├── charge_counter_two_levels.csv   cycles of C23 and C24 at the lower level of the charge counter
│   ├── data_dictionary.csv        units and meaning of every column
│   ├── reference_tests/C12.parquet ... C34.parquet      records of the reference tests
│   ├── fast_charge_curves/C3.parquet ...                fast charge of every ageing cycle, 0.5 Ah grid
│   ├── fast_charge_0p1s/C12.parquet ...                 first fast charge after each reference test, 0.1 s;
│   │                                               group 1: every 50 cycles
│   ├── full_cycles_0p1s/C3.parquet ...             group 1: whole cycle every 100 cycles, 0.1 s
│   ├── steps/C3.parquet ...                             every cycler step of the whole history, with flags
│   └── precondition/precondition_tests.parquet         precondition tests of C17 to C24
├── code/            build_dataset.py, xlsxrows.c, remove_faulty_records.py, flag_charge_counter.py (groups 2, 3);
│                    extract_folder.py, build_group4.py, plot_group4.py (C12 to C15, C33, C34);
│                    extract_group1.py, build_group1.py, plot_group1.py (group 1)
└── results/         capacity_group1.png, capacity_16cells.png, capacity_C12_C15_C33_C34.png, checks.md (checks of the dataset)
```

Total 530 MB, 124 data files, largest 21 MB (built from 249 GB of compressed cycler exports for groups 2 to 4 and 266 GB of csv exports for group 1).

| File | Resolution | Content |
|---|---|---|
| `reference_tests/<cell>` | charges and discharges 1 s; pulses and short rests 0.1 s; long rests 1 s for 60 s, then 10 s | time, current `I` (A, positive = charge), voltage `V`, charge of the step `Q` (Ah), `T_cell`, reference-test number `rpt`, kind of step `segment` |
| `fast_charge_curves/<cell>` | one row per 0.5 Ah of charge | for each ageing cycle: charge `Q_Ah`, time `t_s`, mean current, mean, highest and lowest voltage (the envelope of the pulses), temperature |
| `fast_charge_0p1s/<cell>` | 0.1 s | every record of the fast charge of the first ageing cycle after each reference test |
| `steps/<cell>` | one row per cycler step | start, end, current, voltage, charge, temperature, programmed values, `valid`, `fault`, `remove_reason` |

All columns are explained in `data/data_dictionary.csv`.

## 4. How to use it

Python 3.10 or newer with pandas and pyarrow (`pip install pandas pyarrow`).

```python
import pandas as pd

cells = pd.read_csv('data/cells.csv')                  # overview
rt = pd.read_csv('data/reference_tests.csv')           # one row per reference test

# capacity against ageing for one cell, only trustworthy charges
c = rt[(rt.cell == 'C29') & ~rt.charge_suspect & ~rt.no_clean_test_before]
print(c[['ageing_cycles_before', 'Q_charge_0p5C_Ah', 'T_cell_rest_degC']])

# 0.5C charge curves (voltage against charge) of one reference test
r = pd.read_parquet('data/reference_tests/C29.parquet')
chg = r[(r.rpt == 10) & r.segment.astype(str).str.startswith('full charge CCCV')]

# pulse test of one reference test (10 s pulses at 50 A, 0.1 s records)
pulses = r[(r.rpt == 10) & r.segment.astype(str).str.startswith('pulse')]

# fast charge of every ageing cycle: voltage against charge
fc = pd.read_parquet('data/fast_charge_curves/C29.parquet')
cycle_500 = fc[fc.age_cycle == 500][['Q_Ah', 'V_mean', 'V_max', 'V_min', 'T_cell']]
```

```python
# group 1: charge at 2C of every cycle, corrected for unrecorded time
a = pd.read_csv('data/ageing_cycles.csv', low_memory=False)
c7 = a[a.cell == 'C7'][['age_cycle', 'Q_charged_clock_Ah', 'T_fast_charge_degC']]

# one whole cycle of group 1 at 0.1 s
w = pd.read_parquet('data/full_cycles_0p1s/C7.parquet')
cycle_1001 = w[w.age_cycle == 1001]
```

**Which values to use**
- **Capacity, group 1:** `Q_charged_clock_Ah` in `ageing_cycles.csv` (valid for all cycles but one), or `Q_discharged_clock_Ah` where it is given.
- **Capacity, groups 2 to 4:** `Q_charge_0p5C_Ah` in `reference_tests.csv` (full 0.5C charge from 2.8 V). Leave out rows with `charge_suspect`. Rows with `no_clean_test_before` cannot be checked against a clean test of the same cell; for C13, C14, C15 and C34 this holds for all tests, but their charges follow the fast charges (Section 5).
- **Discharge capacity and pulse resistance:** only tests with `discharge_fault = false` (and `pulse_test_valid = true` for pulses). Removed discharges are not in the record files.
- **Ageing cycles:** the fast charges are kept for all cycles. Discharge values of cycles with `fault` should not be used.
- **Temperature:** use the measured `T_cell` or `T_cell_rest_degC`; the stated chamber temperature was often not reached.
- **Comparing charging methods:** the methods differ also in temperature history and in the periods affected by the fault (section 5).

## 5. Channel fault: what was removed

A fault of the cycler channels, together with the thermal chamber, made the recorded **discharge** current wrong or missing for long periods: the file shows zero or the programmed value while the real current was lower (often 20, 15, 10 or 5 A instead of 25 A). These rules find the faulty steps:

1. **Current missing:** a discharge or drive-cycle step whose recorded current is below 1 A in more than half of its records (more than 90 % for steps shorter than 60 s) while the voltage falls by more than 50 mV.
2. **Current wrong:** a 0.5C reference discharge whose charge balance (charge of the full charge divided by the duration of the discharge) differs from 25 A by more than 1 A.
3. **Charge balance of an ageing cycle:** a cycle runs from 2.8 V to 4.3 V and back, so discharge / charge must be near 1. Outside 0.97 to 1.03 the discharge steps of the cycle are removed. Clean cells (C17, C18, C21, C22 early) give 1.000 to 1.003.
4. **Suspect charge (flag only):** in a test with a faulty discharge, a full 0.5C charge more than 1 Ah above the last clean test of the cell is flagged `charge_suspect`. This applied to 15 tests of C27, where the charge jumps from 47.8 to 55.0 Ah when the fault starts; all reference charges of C27 from cycle 550 on are now removed (see below).

Faulty steps are removed; in a reference test with a faulty discharge, only the full charges and the rests after them are kept, because the state of charge of the other steps is unknown. Nothing is repaired or reconstructed. Every removed step is listed in `steps/` (`valid = false`, `remove_reason`) and summarised by period in `removed_periods.csv`.

**Size of the problem:** 312 of the 537 reference tests of C17 to C32 and 239 of the 257 of C12 to C15, C33 and C34 have removed discharges. In C23, C24, C26, C27, C28 and C31 the ageing discharges are faulty from the first cycle. C26 and C31 have no clean reference test, so their charges cannot be checked against a clean one (`no_clean_test_before`). The charges look unaffected in all cells except C27, but this was checked only by rule 4, not proven.

### Second cleaning step (27 December 2026)

Later checks compared independent measurements of the same cell and found four more faults. The values are removed (empty field or missing records), not corrected. A value is removed only if another measurement of the same cell contradicts it, never because of its capacity or of an ageing model. All removals are listed in `data/removed_faulty_records.csv`.

| Cell | Removed | Ageing cycles | Evidence |
|---|---|---|---|
| C29 | cell temperature | 2,523 to 2,859 | no warming during the 100 A fast charge (below 0.5 °C, otherwise about 4 to 10 °C); the voltage swing of the pulses does not follow a step of 11 °C |
| C30 | cell temperature | 1 to 2,329 | jumps of 5 to 12 °C without any response of the pulse voltage |
| C32 | cell temperature | all | as C30 |
| C27 | charge of the 0.5C reference charges | from 550 | rises by 16 % against the fast charge of the same cell within one test and stays about 5 % too high |
| C32 | fast charges and all charge values of the ageing cycles | from 2,013 | fast charge jumps from 34 to 48 Ah in one cycle; the voltage curve is stretched by 0.75, so the recorded current is 4/3 of the real one |
| several | `Q_discharged_Ah` and `balance` of cycles with `fault` in `ageing_cycles.csv` | see list | discharge current wrong or missing (rules 1 to 3) |
| several | exact duplicate records in `reference_tests/` | see list | identical rows |

### Third cleaning step (28 December 2026)

**Group 1.** There are no reference tests, so every cycle was checked by itself.

| Cell | Fault | Cycles | Evidence | Action |
|---|---|---|---|---|
| all | time that is not recorded: 0.1 s in each current pulse, and in the drive cycle | all | clock time against number of records: 100 to 120 s in a pulsed charge, 310 s (WLTP) and 625 s (WLTPBP) in a drive cycle | recorded value kept; second value with the missing time filled at the mean current of the step (`..._clock_Ah`) |
| C4 | discharge counted 7 % above the charge | from 1,921 | the balance changes from 1.00 to 1.07 within two cycles; charge, its time and its voltage do not change | discharge values removed |
| C5 | as C4 | from 1,246 | as C4 | discharge values removed |
| C9 | current of the 100 A discharges recorded as zero | from 1,708 | voltage falls from 4.2 to 2.8 V, but only the charge of the drive cycle is counted | discharge values removed |
| C5, C8 | test interrupted within a step | 1,454; 2,372 | gaps of 4.2 h and 26 min | discharge values removed |
| C7, C8 | balance outside 0.97 to 1.03 near the end of life | 1 and 12 cycles | charge and discharge differ by more than 0.5 Ah | discharge values removed |
| C8 | charge missing | 2,441 | only part of the cycle recorded | values removed |
| C6 | temperature jump above 3 °C within 1 s | 1,428 | sensor | temperature values of the cycle removed |

After the correction, the balance of the cells is 1.00 (C3, C4, C5), 0.99 (C6, C7) and 0.99 (C8, C9). The one-hour jump of the clock on 26 March 2023 is the change to summer time. The counted charge agrees with the laboratory's own summary table within 0.01 Ah for the 14,172 cycles that both contain.

**Real, and kept:** the charge of C5 is about 1 Ah lower at cycles 1,376 to 1,454, between two interruptions of the test. The charging voltage is 26 mV higher at every state of charge, which fits an added series resistance of about 0.26 mΩ, for example at a terminal. This explanation is not confirmed by a laboratory note.

**Charge counter of C23 and C24 (5 Hz pulses): two levels, nothing removed.** In 248 cycles of C23 and 909 of C24 the counter shows 3 to 14 % less charge than in the neighbouring cycles, while time and voltage of the fast charge are the same (median difference below 1 mV; about 30 to 46 mV expected if the charge were lower). The discharge shows which level is right: in the first 250 cycles of C24, where the discharge is valid, discharge / charge is 1.004 at the lower level and 0.955 at the usual level, with the same discharge. The **usual** level is therefore too high, by about 5 % there. Pulses of 0.1 s are recorded with one value each 0.1 s, which probably causes this. The cycles at the lower level are listed in `charge_counter_two_levels.csv`.

**Charge counter of the pulsed cells (not corrected).** The charge axis of the fast charge can be compared between cells through the voltage in the pauses of the pulses. Relative to C25, the counted charge has to be multiplied by 1.12 (C27), 1.07 (C29), 0.98 (C19) and 0.92 (C23, usual level); C17 and C21 agree within 1 %. The recorded charge and mean current of pulsed cells therefore have a scale error of up to about 12 %. The 0.5C charges of the reference tests have no pulses.

**Real, and kept:** the 26 to 28 °C in April 2024 in group 3 (about cycles 800 to 860), because the pulse voltage follows it. The capacities measured there are about 1 to 2 % too high for a comparison at 20 °C.

### C12 to C15, C33 and C34 (28 December 2026)

The same rules were applied, with one addition (rule 2b): a constant-current discharge in a reference test is faulty when its recorded mean current differs by more than 10 % from the programmed current. Without it, C13 from cycle 800 on (100 A programmed, about 1.3 A recorded) would have passed as clean.

- 239 of the 257 reference tests of these cells have removed discharges. Clean tests: C12 up to cycle 800 (17 tests) and the first test of C33. C13, C14, C15 and C34 have none.
- The real discharge current was much lower than programmed. The charge of the full charge divided by the duration of the 0.5C discharge gives mostly 20, 15, 10 or 5 A instead of 25 A, and 33 to 47 A (C13) and 53 to 60 A (C33) where 100 A was programmed. The discharges of the ageing cycles were slower as well: the last 100 A discharge of C13 took 24 min at first and about 60 min after 1,400 cycles.
- **The charges are not affected as far as can be checked:** the full 0.5C charge is 0.95 to 0.99 of the fast charge of the next cycles in all six cells, and this ratio does not step when the fault starts or changes. It rises only near the end of life, when the fast charge loses more than the slow one.
- C33 and C34 were at about 20 °C (first weeks up to 26 °C) until early April 2024 and at about 30 °C from 15 April 2024 on. At this change, after a pause of about five days, the charge rises by 2 % (0.5C) and by 3 to 4 % (fast charge). This is not a recovery of the cell alone; compare values only within one of the two periods.
- One workbook in the folder of C34 (test 240025-1-4-2818576026) has no records and belongs to C32, where the full test is present.

**Kept as recorded:** in C28 the test program from cycle 1,746 on also ran very short charges (below 1 Ah), which are counted as ageing cycles.

## 6. Known gaps

- C23, test 250151-1-4-29: the first file and files 20 to 27 of the export hold rows of other dates; they are left out (15 to 16 December 2023 and 8 to 18 January 2024 missing).
- C28: from cycle 1,750 the test program ran only the 2 h rest in place of the reference test (21 tests), C26 once. These are not in `reference_tests.csv`; their steps are in `steps/`.
- C24, test 250152-1-4-70 (August to September 2024): no temperature record.
- Two full charges (C17, C19) contain a 13 min pause, one of C34 (reference test 10) a 9 min pause.
- Duplicated exports of the same test are used once.
- Group 1: no data of a cell C10 are available.
- Group 1: no temperature record in C7 at cycles 2,271 to 2,341 and in C8 at cycles 2,071 to 2,136.
- **Possibly unrecorded cycles.** In C29 (at cycle 2,723) and C30 (at cycle 2,330) the capacity falls across a long gap between two tests, while it recovers in all other gaps. From the local loss per cycle this would be about 130 (80 to 200) and 64 ageing cycles that are not in the export. This is an estimate, not a record.
- C34: 78 cycles may be missing at cycle 551 by the same estimate; the test of 1 to 2 March 2024 stopped after one reference test.
- C27: the export of one test (240024-1-2-2818574147, 14 June to 8 July 2024) and three files of the next one are missing. By the test plan about 240 ageing cycles are not recorded at cycle 1,393, so the cell is older from there on than its cycle number says.

## 7. Checks

From `results/checks.md`:
- 1,229 full charges: the last record agrees with the cycler's step value within 0.0014 Ah; the current integrated over the 1 s records agrees within 0.05 Ah except for the two charges with a pause (0.052 and 0.055 Ah).
- 225 reference tests with kept 0.5C discharges: their charge balance gives 24.83 to 25.22 A.
- C12 to C15, C33, C34: 516 full charges; the last record agrees with the cycler's step value within 0.0011 Ah, the integrated current within 0.03 Ah except for the charge with the pause.
- Group 1: 1,540 raw files read without error, no missing cycle; the 0.1 s records integrate to the counted charge within 0.008 Ah.
- All files reread from disk.

## 8. Rebuild from the cycler exports

The cycler exports (Neware .xlsx in three zip archives, 165 GB, and folders, 84 GB) are not in this repository. With them:

```
gcc -O3 -o code/xlsxrows code/xlsxrows.c -lm
python code/build_dataset.py extract C17_CC_WLTP.zip work --jobs 4 --bin code/xlsxrows
python code/build_dataset.py extract C20_1HzPCC_WLTP.zip work --jobs 4 --bin code/xlsxrows
python code/build_dataset.py extract C32_01HzPCC_WLTP.zip work --jobs 4 --bin code/xlsxrows
python code/build_dataset.py assemble work data
python code/remove_faulty_records.py data
python code/flag_charge_counter.py data
```

C12 to C15, C33 and C34 (workbooks in folders, 84 GB; RAWDIR holds one folder per cell):

```
python code/extract_folder.py RAWDIR work4 --cells C12,C13,C14,C15,C33,C34 --jobs 12
python code/build_group4.py work4 data
python code/plot_group4.py data results
```

Group 1 (csv exports, one folder per cell, 266 GB):

```
python code/extract_group1.py RAWDIR work1 --cells C3,C4,C5,C6,C7,C8,C9 --jobs 10
python code/build_group1.py work1 data C3 C4 C5 C6 C7 C8 C9
python code/plot_group1.py data results
```

About 70 minutes on 4 cores for groups 2 and 3, 12 minutes with 10 processes for group 1. The fault rules are in `apply_removal`, `detect_faults` and `flag_charges` of `build_dataset.py`.

## 9. Credits, licence and citation

- **Acknowledgement:** this work was supported by the Villum Investigator project Smart Battery, no. 222860.
- **Tests:** AAU Energy, Aalborg University. Test plan and tests by Yunhong Che and Yusheng Zheng.
- **Cleaning, curation and code:** AI-VOLT group, AAU Energy (Remus Teodorescu).
- **Project reference:** R. Teodorescu, X. Sui, S. B. Vilsen, P. Bharadwaj, A. Kulkarni, D.-I. Stroe, "Smart Battery Technology for Lifetime Improvement", *Batteries* 8 (2022) 169, https://doi.org/10.3390/batteries8100169.
- **Licence:** data CC BY 4.0, code MIT (see `LICENSE` in this folder).
- **Citation:** please cite this repository (folder `calb50-ageing-dataset`) and the project reference above until a dataset DOI is available.

Contact: Remus Teodorescu, AAU Energy, Aalborg University (ret@et.aau.dk).
