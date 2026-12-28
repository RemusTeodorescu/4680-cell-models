# Checks of the dataset (26 Dec 2026, 16 cells)

| cell   |   tests |   with_removed_discharges |   charge_suspect |   temperature_flags |   valid_pulse_tests | expected (new cells)   |
|:-------|--------:|--------------------------:|-----------------:|--------------------:|--------------------:|:-----------------------|
| C17    |      18 |                         0 |                0 |                   6 |                  18 | nan                    |
| C18    |      10 |                         0 |                0 |                   5 |                  10 | nan                    |
| C19    |      14 |                         2 |                0 |                   4 |                  12 | > half                 |
| C20    |      16 |                         8 |                0 |                   3 |                   8 | > half                 |
| C21    |      14 |                         7 |                0 |                   3 |                   7 | nan                    |
| C22    |      11 |                         6 |                0 |                   6 |                   5 | nan                    |
| C23    |      31 |                        25 |                0 |                  22 |                   6 | nan                    |
| C24    |      37 |                        29 |                0 |                  26 |                   8 | nan                    |
| C25    |      51 |                        12 |                0 |                  50 |                  39 | nan                    |
| C26    |      43 |                        43 |                0 |                  43 |                   0 | nan                    |
| C27    |      39 |                        28 |               15 |                  39 |                  11 | late                   |
| C28    |      35 |                         0 |                0 |                  34 |                  35 | all                    |
| C29    |      67 |                        25 |                0 |                  66 |                  42 | late                   |
| C30    |      63 |                        53 |                0 |                  55 |                  10 | all                    |
| C31    |      36 |                        36 |                0 |                  36 |                   0 | late                   |
| C32    |      52 |                        38 |                0 |                  47 |                  14 | all                    |

- Full 0.5C charges: 1,229. Last record against the cycler's step value: within 0.0014 Ah. Current integrated over the 1 s records against the step value: median 0.0011 Ah, two above 0.05 Ah (0.052, 0.055 Ah; both contain a 13 min pause).
- Kept 0.5C discharges: in 225 tests, implied current 24.83 to 25.22 A (limit 24 to 26 A); no kept discharge in a test marked faulty.
- All 69 files reread from disk; 299 MB.
- **Expectations not met (new cells):** C19 2 of 14 and C20 8 of 16 faulty (expected more than half); C28 0 of 35 (expected all), C31 36 of 36 (expected clean at first). The fault does not follow the cycler unit.
- **Assumption only partly held:** charges were assumed unaffected by the fault; in C27 they rise by up to 7 Ah when the fault starts (rule 4).

# Checks of group 1 and of the third cleaning (28 Dec 2026)

| cell | cycles | missing cycles | discharge removed | charge removed | median balance (corrected) | largest difference, 0.1 s records integrated against counter (Ah) |
|:--|--:|--:|--:|--:|--:|--:|
| C3 | 2115 | 0 | 0 | 0 | 0.996 | 0.003 |
| C4 | 1958 | 0 | 38 | 0 | 1.003 | 0.003 |
| C5 | 2001 | 0 | 756 | 0 | 1.002 | 0.003 |
| C6 | 1956 | 0 | 0 | 0 | 0.989 | 0.008 |
| C7 | 2845 | 0 | 1 | 0 | 0.988 | 0.008 |
| C8 | 2468 | 0 | 14 | 1 | 0.994 | 0.008 |
| C9 | 2040 | 0 | 333 | 0 | 0.995 | 0.008 |

- 1,540 raw files read, no error. Overlapping files of C8 (cycles 1951 to 1953) used once.
- Counted charge against the laboratory's summary table: 14,172 cycles, difference within 0.01 Ah; highest temperature identical.
- C23 and C24: 248 and 909 cycles at the lower level of the charge counter; compared with the discharge of the same cycles in C24 (cycles 1 to 250), the lower level is right (balance 1.004) and the usual level too high (0.955).
- All values of groups 2 and 3 in `ageing_cycles.csv` are unchanged against the second cleaning.
- All 100 data files reread from disk; 430 MB.
- The fault of the recorded discharge current known from groups 2 and 3 also occurs in group 1 (C4, C5 and C9, late in the test).

# Checks of C12 to C15, C33 and C34 (28 Dec 2026)

| cell | reference tests | with removed discharges | ageing cycles | full charges | largest difference, integrated current against counter (Ah) |
|:--|--:|--:|--:|--:|--:|
| C12 | 46 | 29 | 2,250 | 92 | 0.005 |
| C13 | 42 | 42 | 2,054 | 84 | 0.005 |
| C14 | 40 | 40 | 2,000 | 80 | 0.005 |
| C15 | 40 | 40 | 1,994 | 80 | 0.005 |
| C33 | 46 | 45 | 2,289 | 92 | 0.006 |
| C34 | 43 | 43 | 2,149 | 88 | below 0.03; 3.88 in one charge with a 559 s pause |

- 67 of 68 raw tests read; the other one has no records and belongs to C32.
- `extract_folder.py` (Python reader for Windows) gives the same rows as `xlsxrows.c` on two sheets of one workbook.
