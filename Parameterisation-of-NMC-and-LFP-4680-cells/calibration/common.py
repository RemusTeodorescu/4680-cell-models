"""Functions shared by the two calibrations: least-squares search, profiles of the cost and 95 % intervals."""
import csv
import os
import sys

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares
from scipy.stats import f as f_distribution

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
DATA = os.path.join(ROOT, "data")
sys.path.insert(0, os.path.join(ROOT, "models"))

# Control volumes per layer: Cu, anode, separator, cathode, Al
GRIDS = {"coarse": (1, 6, 3, 6, 1), "search": (1, 10, 3, 10, 1), "paper": (1, 20, 8, 20, 1)}


class Parameter:
    """A calibrated parameter: its search variable (forward and back), the bounds of the search variable,
    the step of the finite differences, the scale of the trust region and the range of the random starts."""

    def __init__(self, kind, low, high, step, scale, start):
        self.forward, self.back = {"linear": (float, float), "log": (np.log, np.exp),
                                   "log10": (np.log10, lambda v: 10.0 ** v)}[kind]
        self.low, self.high, self.step, self.scale, self.start = low, high, step, scale, start


def table(path):
    """Columns of a CSV file with comment lines '#', numbers where possible."""
    with open(os.path.join(DATA, path)) as f:
        rows = list(csv.DictReader(x for x in f if not x.startswith("#")))
    out = {}
    for k in rows[0]:
        v = [r[k] for r in rows]
        try:
            out[k] = np.array([float(a) if a else np.nan for a in v])
        except ValueError:
            out[k] = np.array(v)
    return out


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def fit(residuals, x0, free, parameters, forward=False, tol=1e-4, max_nfev=40):
    """Minimise the sum of squares of residuals(x) over the parameters in `free`, from the point x0 (dict).
    Derivatives by central differences, or by forward differences with forward=True."""
    P = [parameters[k] for k in free]
    low, high = np.array([p.low for p in P]), np.array([p.high for p in P])
    full = lambda z: dict(x0, **{k: float(p.back(v)) for k, p, v in zip(free, P, z)})
    last = {}

    def f(z):
        key = z.tobytes()
        if key not in last:
            last.clear()
            last[key] = residuals(full(z))
        return last[key]

    def jacobian(z):
        f0, columns = f(z), []
        for i, p in enumerate(P):
            a, b = z.copy(), z.copy()
            a[i] = min(z[i] + p.step, p.high)
            if not forward or a[i] == z[i]:
                b[i] = max(z[i] - p.step, p.low)
            columns.append((residuals(full(a)) - (f0 if b[i] == z[i] else residuals(full(b)))) / (a[i] - b[i]))
        return np.array(columns).T

    z0 = np.clip([p.forward(x0[k]) if x0[k] > 0.0 or p.forward is float else p.low for k, p in zip(free, P)],
                 low + 1e-9, high - 1e-9)
    r = least_squares(f, z0, jac=jacobian, bounds=(low, high), x_scale=[p.scale for p in P],
                      max_nfev=max_nfev, ftol=tol, xtol=tol)
    return dict(x=full(r.x), J=float(2.0 * r.cost), jac=r.jac)


def random_start(parameters, seed):
    rng = np.random.default_rng(seed)
    return {k: float(p.back(rng.uniform(*p.start))) for k, p in parameters.items()}


def correlations(jac):
    c = np.linalg.inv(jac.T @ jac)
    s = np.sqrt(np.diag(c))
    return c / np.outer(s, s)


def effective_number(r):
    """Number of independent values in a curve of residuals, from its autocorrelation."""
    r = np.asarray(r, float)
    n = len(r)
    c = np.correlate(r, r, "full")[n - 1:] / np.arange(n, 0, -1)
    rho = c / c[0]
    k = int(np.argmax(rho <= 0.0)) if (rho <= 0.0).any() else n
    return n / (1.0 + 2.0 * np.sum(rho[1:k] * (1.0 - np.arange(1, k) / n)))


def limit_factor(n_effective, n_parameters):
    """Cost at the 95 % limit of one parameter, relative to the minimum."""
    nu = n_effective - n_parameters
    return 1.0 + f_distribution.ppf(0.95, 1, nu) / nu


def interval(z, J, z_best, J_limit):
    """Range of the search variable z around z_best in which the profile J(z) stays below J_limit."""
    o = np.argsort(z)
    z, J = np.asarray(z, float)[o], np.asarray(J, float)[o]
    g = np.linspace(z[0], z[-1], 20001)
    inside = PchipInterpolator(z, J)(g) <= J_limit
    lo = hi = int(np.argmin(np.abs(g - z_best)))
    while lo > 0 and inside[lo - 1]:
        lo -= 1
    while hi < len(g) - 1 and inside[hi + 1]:
        hi += 1
    return g[lo], g[hi]


def write_rows(name, header, rows):
    """Write a result to calibration/output/."""
    path = os.path.join(HERE, "output", name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)
    print("written:", os.path.relpath(path))
