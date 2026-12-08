import time
from dataclasses import asdict, dataclass

import numpy as np

from data import CAT_IDS, N_DAYS, N_SLOTS
from model import GENOME_LEN, SLOT_OF_GENE, evaluate, fitness, random_genomes, repair


@dataclass
class GAConfig:
    pop_size: int = 80
    max_evals: int = 20_000
    tournament_k: int = 3
    crossover: str = "day"
    pc: float = 0.9
    pm_reset: float = 1.5 / GENOME_LEN
    p_swap: float = 0.3
    constraints: str = "repair"
    penalty: float = 30.0
    elite: int = 2
    seed: int = 1

    def as_dict(self):
        return asdict(self)


def tournament(fit, n, k, rng):
    cand = rng.integers(0, fit.size, size=(n, k))
    return cand[np.arange(n), np.argmin(fit[cand], axis=1)]


def crossover(A, B, cfg, rng):
    n = A.shape[0]
    C1, C2 = A.copy(), B.copy()
    do = rng.random(n) < cfg.pc
    if cfg.crossover == "day":
        mask = np.repeat(rng.random((n, N_DAYS)) < 0.5, N_SLOTS, axis=1) & do[:, None]
    elif cfg.crossover == "onepoint":
        cut = rng.integers(1, GENOME_LEN, size=n)
        mask = (np.arange(GENOME_LEN)[None, :] >= cut[:, None]) & do[:, None]
    else:
        raise ValueError(cfg.crossover)
    C1[mask], C2[mask] = B[mask], A[mask]
    return C1, C2


def mutate(G, cfg, rng):
    G = G.copy()
    n = G.shape[0]
    mask = rng.random(G.shape) < cfg.pm_reset
    for s in range(N_SLOTS):
        m = mask & (SLOT_OF_GENE == s)[None, :]
        G[m] = rng.choice(CAT_IDS[s], size=int(m.sum()))
    for i in np.flatnonzero(rng.random(n) < cfg.p_swap):
        s = rng.integers(N_SLOTS)
        d1, d2 = rng.choice(N_DAYS, 2, replace=False)
        a, b = d1 * N_SLOTS + s, d2 * N_SLOTS + s
        G[i, a], G[i, b] = G[i, b], G[i, a]
    return G


def run_ga(cfg: GAConfig):
    t0 = time.perf_counter()
    rng = np.random.default_rng(cfg.seed)
    N = cfg.pop_size

    def prepare(G):
        if cfg.constraints == "repair":
            G = np.array([repair(g, rng) for g in G])
        ev = evaluate(G)
        return G, ev, fitness(ev, cfg.penalty)

    pop, ev, fit = prepare(random_genomes(N, rng))
    evals = N
    best_feas = {"rating": -np.inf, "g": None}
    hist = {"evals": [], "best_feasible": [], "pop_mean_viol": [], "feasible_share": []}

    def record():
        feas = ev["viol"] == 0
        if feas.any():
            i = np.flatnonzero(feas)[np.argmax(ev["rating"][feas])]
            if ev["rating"][i] > best_feas["rating"]:
                best_feas["rating"], best_feas["g"] = float(ev["rating"][i]), pop[i].copy()
        hist["evals"].append(evals)
        hist["best_feasible"].append(best_feas["rating"])
        hist["pop_mean_viol"].append(float(ev["viol"].mean()))
        hist["feasible_share"].append(float(feas.mean()))

    record()
    while evals < cfg.max_evals:
        n_off = min(N - cfg.elite, cfg.max_evals - evals)
        n_pairs = (n_off + 1) // 2
        par = tournament(fit, 2 * n_pairs, cfg.tournament_k, rng)
        C1, C2 = crossover(pop[par[:n_pairs]], pop[par[n_pairs:]], cfg, rng)
        kids = mutate(np.vstack([C1, C2])[:n_off], cfg, rng)
        kids, kev, kfit = prepare(kids)
        evals += n_off

        keep = np.argsort(fit)[:N - n_off]
        pop = np.vstack([pop[keep], kids])
        ev = {k: np.concatenate([v[keep], kev[k]]) for k, v in ev.items()}
        fit = np.concatenate([fit[keep], kfit])
        record()

    ib = int(np.argmin(fit))
    return {"best_feasible_rating": best_feas["rating"], "best_feasible_g": best_feas["g"],
            "final_best_g": pop[ib].copy(), "final_best_viol": float(ev["viol"][ib]),
            "final_best_rating": float(ev["rating"][ib]),
            "evals": evals, "time": time.perf_counter() - t0, "history": hist}
