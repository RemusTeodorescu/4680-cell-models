"""Readers for the resistor tests on cell c4 (../lab_data/resistor_tests, see the README there)."""
import os, glob, numpy as np, pandas as pd
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lab_data", "resistor_tests")
def read(tag):
    """Return t (s), V (V), I (A, charge positive), Q (Ah), T (deg C) of the file whose name contains `tag`."""
    f = glob.glob(os.path.join(DATA, "*" + tag + "*.csv.gz"))[0]; d = pd.read_csv(f)
    z = np.zeros(len(d))
    return (d["time_s"].values, d["voltage_V"].values, d["current_mA"].values / 1e3 if "current_mA" in d else z,
            d["charge_mAh"].values / 1e3 if "charge_mAh" in d else z, d["can_temperature_C"].values)
