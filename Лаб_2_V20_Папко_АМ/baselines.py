import itertools
import time

import numpy as np

from data import (BUDGET, CAT_IDS, COST, KCAL, KCAL_MAX, KCAL_MIN, MAX_REPEAT, N_DAYS,
                  N_DISHES, PROT, PROT_MIN, RATE)
from model import evaluate, random_genomes, repair

COMBOS = np.array(list(itertools.product(*CAT_IDS)))
C_KCAL, C_PROT = KCAL[COMBOS].sum(1), PROT[COMBOS].sum(1)
C_COST, C_RATE = COST[COMBOS].sum(1), RATE[COMBOS].sum(1)
C_OK = (C_KCAL >= KCAL_MIN) & (C_KCAL <= KCAL_MAX) & (C_PROT >= PROT_MIN)


def greedy():
    t0 = time.perf_counter()
    counts = np.zeros(N_DISHES, dtype=int)
    menu, spent = [], 0.0
    for d in range(N_DAYS):
        share = (BUDGET - spent) / (N_DAYS - d)
        ok = C_OK & (C_COST <= share) & (counts[COMBOS] < MAX_REPEAT).all(1)
        if menu:
            ok &= (COMBOS != menu[-1]).all(1)
        if not ok.any():
            raise RuntimeError("жадная эвристика не нашла допустимый день")
        i = np.flatnonzero(ok)[np.lexsort((C_COST[ok], -C_RATE[ok]))[0]]
        menu.append(COMBOS[i])
        counts[COMBOS[i]] += 1
        spent += C_COST[i]
    g = np.concatenate(menu)
    return {"g": g, "rating": float(evaluate(g)["rating"][0]), "time": time.perf_counter() - t0}


def random_feasible_search(max_evals, seed, repaired=True, batch=80):
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    best_r, best_g, evals = -np.inf, None, 0
    hist = {"evals": [], "best_feasible": []}
    while evals < max_evals:
        n = min(batch, max_evals - evals)
        G = random_genomes(n, rng)
        if repaired:
            G = np.array([repair(g, rng) for g in G])
        ev = evaluate(G)
        evals += n
        feas = np.flatnonzero(ev["viol"] == 0)
        if feas.size:
            i = feas[np.argmax(ev["rating"][feas])]
            if ev["rating"][i] > best_r:
                best_r, best_g = float(ev["rating"][i]), G[i].copy()
        hist["evals"].append(evals)
        hist["best_feasible"].append(best_r)
    return {"best_feasible_rating": best_r, "best_feasible_g": best_g, "evals": evals,
            "time": time.perf_counter() - t0, "history": hist}
