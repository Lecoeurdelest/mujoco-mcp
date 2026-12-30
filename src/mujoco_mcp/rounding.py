import numpy as np


def finite(values):
    exact = np.asarray(values, dtype=float) + 0.0
    known = np.isfinite(exact)
    return exact.tolist() if known.all() else np.where(known, exact, None).tolist()


def rounded(values, precision: int):
    exact = np.asarray(values, dtype=float)
    with np.errstate(over="ignore", invalid="ignore"):
        result = np.round(exact, precision)
    return finite(np.where(np.isfinite(result), result, exact))
