import time

import numpy as np

from ga import reflect


def random_search(f, lower, upper, d, max_evals, seed, batch=100):
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    best_f, best_x = np.inf, None
    evals = 0
    hist = {"evals": [], "best": []}
    while evals < max_evals:
        n = min(batch, max_evals - evals)
        X = rng.uniform(lower, upper, size=(n, d))
        fx = f(X)
        evals += n
        i = int(np.argmin(fx))
        if fx[i] < best_f:
            best_f, best_x = float(fx[i]), X[i].copy()
        hist["evals"].append(evals)
        hist["best"].append(best_f)
    return {"best_x": best_x, "best_f": best_f, "evals": evals,
            "time": time.perf_counter() - t0, "history": hist}


def hill_climber(f, lower, upper, d, max_evals, seed, step=0.01, record_every=100):
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    lo, hi = np.full(d, float(lower)), np.full(d, float(upper))
    x = rng.uniform(lo, hi)
    fx = float(f(x))
    evals = 1
    hist = {"evals": [], "best": []}
    while evals < max_evals:
        y = reflect(x + rng.normal(0, step * (hi - lo), d), lo, hi)
        fy = float(f(y))
        evals += 1
        if fy < fx:
            x, fx = y, fy
        if evals % record_every == 0:
            hist["evals"].append(evals)
            hist["best"].append(fx)
    return {"best_x": x, "best_f": fx, "evals": evals,
            "time": time.perf_counter() - t0, "history": hist}
