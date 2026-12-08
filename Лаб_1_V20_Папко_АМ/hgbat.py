import numpy as np

LOWER, UPPER = -15.0, 15.0


def hgbat(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    single = X.ndim == 1
    X = np.atleast_2d(X)
    d = X.shape[1]
    s2 = np.sum(X * X, axis=1)
    s1 = np.sum(X, axis=1)
    f = np.sqrt(np.abs(s2 * s2 - s1 * s1)) + (0.5 * s2 + s1) / d + 0.5
    return f[0] if single else f


def optimum(d: int) -> np.ndarray:
    return -np.ones(d)
