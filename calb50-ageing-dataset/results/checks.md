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
