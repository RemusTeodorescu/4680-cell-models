# Curves of the Tesla 4680 cell from the raw data of Ank et al. (2023)

M. Ank et al., Lithium-ion cells in automotive applications: Tesla 4680 cylindrical cell teardown and
characterization, J. Electrochem. Soc. 170, 120536 (2023), doi:10.1149/1945-7111/ad14d0. Raw data: mediaTUM,
doi:10.14459/2023mp1725661, CC BY 4.0. Please cite both when you use these files.

`calibration/prepare_ank2023.py` makes them from the raw data. They are the measurements used for the NMC cell in the
paper (version 1.3).

| File | Content |
|---|---|
| `three_electrode_c43.csv` | Potentials of both electrodes against Li/Li+ in the three-electrode cell, charge and discharge at C/43, 25 °C |
| `pocv_c20.csv` | C/20 charge and discharge of cell 536-828, the cell of the thermal test; its C/20 and C/3 capacities are in the header |
| `charges_electrical.csv` | Cell 536-828 in the test holder: charge at 1C and 2C to 4.2 V, 1800 s of rest, discharge at C/3; current, voltage, charge and the contact sensor at the centre of the can |
| `charges_can_temperature.csv` | The same tests: thermal camera at the cap, the centre and the bottom of the can, means over 10 s, over the chamber temperature |
| `pulse_resistance.csv` | Cell 186-828, 25 °C: resistance 0.02 to 10 s after the start of the pulses at 0.5C, 1C and 1.5C, both directions, 10 to 90 % state of charge |

Used in the calibration: the two charges with their rests, and the resistance after 0.1 and 10 s of the 1C discharge
pulses at 20, 40, 60 and 80 %. The potentials and the C/20 curves give the electrode capacities and windows
(`calibration/nmc_electrodes.py`). Everything else is a test.
