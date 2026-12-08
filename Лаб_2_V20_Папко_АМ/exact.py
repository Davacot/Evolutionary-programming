import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from data import (BUDGET, CAT, COST, KCAL, KCAL_MAX, KCAL_MIN, MAX_REPEAT, N_DAYS, N_DISHES,
                  N_SLOTS, PROT, PROT_MIN, RATE)


def solve_exact(time_limit=120.0):
    n = N_DAYS * N_DISHES
    idx = lambda d, j: d * N_DISHES + j
    rows, lo, hi = [], [], []

    def add(coef, l, h):
        rows.append(coef)
        lo.append(l)
        hi.append(h)

    for d in range(N_DAYS):
        for s in range(N_SLOTS):
            a = np.zeros(n)
            a[[idx(d, j) for j in np.flatnonzero(CAT == s)]] = 1
            add(a, 1, 1)
        a = np.zeros(n)
        a[idx(d, 0):idx(d, 0) + N_DISHES] = KCAL
        add(a, KCAL_MIN, KCAL_MAX)
        a = np.zeros(n)
        a[idx(d, 0):idx(d, 0) + N_DISHES] = PROT
        add(a, PROT_MIN, np.inf)
    add(np.tile(COST, N_DAYS), 0, BUDGET)
    for j in range(N_DISHES):
        a = np.zeros(n)
        a[[idx(d, j) for d in range(N_DAYS)]] = 1
        add(a, 0, MAX_REPEAT)
        for d in range(N_DAYS - 1):
            a = np.zeros(n)
            a[[idx(d, j), idx(d + 1, j)]] = 1
            add(a, 0, 1)

    res = milp(-np.tile(RATE, N_DAYS), constraints=LinearConstraint(np.array(rows), lo, hi),
               integrality=np.ones(n), bounds=Bounds(0, 1),
               options={"time_limit": time_limit})
    if res.x is None:
        return None
    X = np.round(res.x).reshape(N_DAYS, N_DISHES)
    M = np.array([[int(np.flatnonzero((X[d] > 0) & (CAT == s))[0]) for s in range(N_SLOTS)]
                  for d in range(N_DAYS)])
    return {"g": M.ravel(), "rating": float(-res.fun), "status": res.message,
            "optimal": res.status == 0}


if __name__ == "__main__":
    from model import describe
    r = solve_exact()
    print(r["status"], r["rating"])
    print(describe(r["g"]))
