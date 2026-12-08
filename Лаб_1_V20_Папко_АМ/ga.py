import time
from dataclasses import dataclass, asdict
from typing import Callable, Optional

import numpy as np


@dataclass
class GAConfig:
    pop_size: int = 100
    max_evals: int = 70_000
    selection: str = "tournament"
    tournament_k: int = 3
    rank_pressure: float = 1.8
    crossover: str = "sbx"
    pc: float = 0.9
    eta_c: float = 15.0
    blx_alpha: float = 0.5
    pm: Optional[float] = None
    sigma0: float = 0.1
    adaptive_sigma: bool = True
    sigma_min: float = 1e-9
    sigma_max: float = 0.5
    adapt_factor: float = 0.85
    target_success: float = 0.2
    elite: int = 2
    restart_stall: int = 20
    restart_tol: float = 1e-6
    seed: int = 1

    def as_dict(self):
        return asdict(self)


def reflect(X: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    r = hi - lo
    y = np.mod(X - lo, 2.0 * r)
    y = np.where(y > r, 2.0 * r - y, y)
    return lo + y


def select_parents(fit: np.ndarray, n: int, cfg: GAConfig, rng: np.random.Generator) -> np.ndarray:
    N = fit.size
    if cfg.selection == "tournament":
        cand = rng.integers(0, N, size=(n, cfg.tournament_k))
        winners = np.argmin(fit[cand], axis=1)
        return cand[np.arange(n), winners]
    if cfg.selection == "rank":
        order = np.argsort(fit)
        ranks = np.empty(N)
        ranks[order] = np.arange(N - 1, -1, -1)
        s = cfg.rank_pressure
        p = ((2 - s) + 2 * (s - 1) * ranks / (N - 1)) / N
        cum = np.cumsum(p)
        cum[-1] = 1.0
        start = rng.random() / n
        pts = start + np.arange(n) / n
        idx = np.searchsorted(cum, pts)
        return rng.permutation(idx)
    raise ValueError(cfg.selection)


def crossover(P1, P2, lo, hi, cfg: GAConfig, rng):
    n, d = P1.shape
    C1, C2 = P1.copy(), P2.copy()
    do = rng.random(n) < cfg.pc
    if not np.any(do):
        return C1, C2
    a, b = P1[do], P2[do]
    if cfg.crossover == "sbx":
        u = rng.random(a.shape)
        beta = np.where(u <= 0.5,
                        (2 * u) ** (1 / (cfg.eta_c + 1)),
                        (1 / (2 * (1 - u))) ** (1 / (cfg.eta_c + 1)))
        swap = rng.random(a.shape) < 0.5
        c1 = 0.5 * ((1 + beta) * a + (1 - beta) * b)
        c2 = 0.5 * ((1 - beta) * a + (1 + beta) * b)
        c1 = np.where(swap, a, c1)
        c2 = np.where(swap, b, c2)
    elif cfg.crossover == "blx":
        mn, mx = np.minimum(a, b), np.maximum(a, b)
        ext = cfg.blx_alpha * (mx - mn)
        c1 = rng.uniform(mn - ext, mx + ext)
        c2 = rng.uniform(mn - ext, mx + ext)
    else:
        raise ValueError(cfg.crossover)
    C1[do], C2[do] = c1, c2
    return C1, C2


def run_ga(f: Callable, lower, upper, d: int, cfg: GAConfig):
    t0 = time.perf_counter()
    rng = np.random.default_rng(cfg.seed)
    lo = np.full(d, float(lower)) if np.isscalar(lower) else np.asarray(lower, float)
    hi = np.full(d, float(upper)) if np.isscalar(upper) else np.asarray(upper, float)
    width = hi - lo
    pm = cfg.pm if cfg.pm is not None else 1.0 / d
    N = cfg.pop_size
    sigma = cfg.sigma0

    pop = rng.uniform(lo, hi, size=(N, d))
    fit = f(pop)
    evals = N
    ib = int(np.argmin(fit))
    best_x, best_f = pop[ib].copy(), float(fit[ib])

    hist = {"evals": [evals], "best": [best_f], "pop_best": [float(fit.min())],
            "pop_mean": [float(fit.mean())], "sigma": [sigma]}
    restarts, stall, stall_ref = 0, 0, best_f

    while evals < cfg.max_evals:
        if cfg.restart_stall and stall >= cfg.restart_stall:
            n_new = min(N - 1, cfg.max_evals - evals)
            new = rng.uniform(lo, hi, size=(n_new, d))
            new_f = f(new)
            evals += n_new
            pop = np.vstack([best_x[None, :], new, pop[np.argsort(fit)[1:N - n_new]]])
            fit = np.concatenate([[best_f], new_f, np.sort(fit)[1:N - n_new]])
            sigma = cfg.sigma0
            restarts, stall, stall_ref = restarts + 1, 0, best_f
            continue
        n_off = min(N - cfg.elite, cfg.max_evals - evals)
        n_pairs = (n_off + 1) // 2
        par = select_parents(fit, 2 * n_pairs, cfg, rng)
        i1, i2 = par[:n_pairs], par[n_pairs:]
        C1, C2 = crossover(pop[i1], pop[i2], lo, hi, cfg, rng)
        kids = np.vstack([C1, C2])[:n_off]
        pf = np.minimum(fit[i1], fit[i2])
        parent_best = np.concatenate([pf, pf])[:n_off]

        mask = rng.random(kids.shape) < pm
        none = ~mask.any(axis=1)
        mask[none, rng.integers(0, d, none.sum())] = True
        kids = kids + mask * rng.normal(0.0, 1.0, kids.shape) * sigma * width
        kids = reflect(kids, lo, hi)

        kf = f(kids)
        evals += n_off

        if cfg.adaptive_sigma:
            success = np.mean(kf < parent_best)
            if success > cfg.target_success:
                sigma /= cfg.adapt_factor
            else:
                sigma *= cfg.adapt_factor
            sigma = float(np.clip(sigma, cfg.sigma_min, cfg.sigma_max))

        order = np.argsort(fit)
        keep = order[:N - n_off]
        pop = np.vstack([pop[keep], kids])
        fit = np.concatenate([fit[keep], kf])

        ib = int(np.argmin(fit))
        if fit[ib] < best_f:
            best_f, best_x = float(fit[ib]), pop[ib].copy()
        if best_f < stall_ref - cfg.restart_tol:
            stall, stall_ref = 0, best_f
        else:
            stall += 1

        hist["evals"].append(evals)
        hist["best"].append(best_f)
        hist["pop_best"].append(float(fit.min()))
        hist["pop_mean"].append(float(fit.mean()))
        hist["sigma"].append(sigma)

    return {"best_x": best_x, "best_f": best_f, "evals": evals, "restarts": restarts,
            "time": time.perf_counter() - t0, "history": hist}
