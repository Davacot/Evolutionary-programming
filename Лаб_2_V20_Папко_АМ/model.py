import numpy as np

from data import (BUDGET, CAT, CAT_IDS, COST, DAYS, KCAL, KCAL_MAX, KCAL_MIN, MAX_REPEAT,
                  N_DAYS, N_DISHES, N_SLOTS, NAMES, PROT, PROT_MIN, RATE, SLOTS)

GENOME_LEN = N_DAYS * N_SLOTS
SLOT_OF_GENE = np.tile(np.arange(N_SLOTS), N_DAYS)


def random_genomes(n, rng):
    G = np.empty((n, GENOME_LEN), dtype=int)
    for s in range(N_SLOTS):
        cols = np.flatnonzero(SLOT_OF_GENE == s)
        G[:, cols] = rng.choice(CAT_IDS[s], size=(n, cols.size))
    return G


def day_violation(k, p):
    return (np.maximum(0, KCAL_MIN - k) + np.maximum(0, k - KCAL_MAX)) / 100.0 \
        + np.maximum(0, PROT_MIN - p) / 10.0


def evaluate(G):
    G = np.atleast_2d(G)
    P = G.shape[0]
    M = G.reshape(P, N_DAYS, N_SLOTS)
    k = KCAL[M].sum(2)
    p = PROT[M].sum(2)
    cost = COST[G].sum(1)
    rating = RATE[G].sum(1)
    v_day = day_violation(k, p).sum(1)
    v_budget = np.maximum(0, cost - BUDGET) / 100.0
    counts = np.zeros((P, N_DISHES), dtype=int)
    np.add.at(counts, (np.repeat(np.arange(P), GENOME_LEN), G.ravel()), 1)
    v_rep = np.maximum(0, counts - MAX_REPEAT).sum(1).astype(float)
    v_adj = (M[:, 1:, :] == M[:, :-1, :]).sum((1, 2)).astype(float)
    viol = v_day + v_budget + v_rep + v_adj
    return {"rating": rating, "cost": cost, "viol": viol, "v_day": v_day,
            "v_budget": v_budget, "v_rep": v_rep, "v_adj": v_adj}


def fitness(ev, penalty):
    return -ev["rating"] + penalty * ev["viol"]


def _variety_ok(M, counts, d, j):
    s = CAT[j]
    if counts[j] >= MAX_REPEAT:
        return False
    if d > 0 and M[d - 1, s] == j:
        return False
    if d < N_DAYS - 1 and M[d + 1, s] == j:
        return False
    return True


_ALL = np.arange(N_DISHES)
_PAD = np.full((1, N_SLOTS), -1)


def _moves(M, counts):
    Mp = np.vstack([_PAD, M, _PAD])
    old = M[:, CAT]
    allowed = (counts[None, :] < MAX_REPEAT) & (old != _ALL) \
        & (Mp[:-2][:, CAT] != _ALL) & (Mp[2:][:, CAT] != _ALL)
    return old, allowed


def repair(g, rng):
    M = g.reshape(N_DAYS, N_SLOTS).copy()
    counts = np.bincount(M.ravel(), minlength=N_DISHES)

    for idx in rng.permutation(GENOME_LEN):
        d, s = divmod(idx, N_SLOTS)
        j = M[d, s]
        bad = counts[j] > MAX_REPEAT or (d > 0 and M[d - 1, s] == j) \
            or (d < N_DAYS - 1 and M[d + 1, s] == j)
        if not bad:
            continue
        counts[j] -= 1
        M[d, s] = -1
        cand = [c for c in CAT_IDS[s] if c != j and _variety_ok(M, counts, d, c)]
        if cand:
            cand = np.array(cand)
            best = cand[np.lexsort((-RATE[cand], np.abs(KCAL[cand] - KCAL[j])))[0]]
        else:
            best = j
        M[d, s] = best
        counts[best] += 1

    def apply(d, j, o):
        counts[o] -= 1
        counts[j] += 1
        M[d, CAT[j]] = j

    for _ in range(4 * N_DAYS):
        k, p = KCAL[M].sum(1), PROT[M].sum(1)
        cur = day_violation(k, p)
        if not cur.any():
            break
        old, allowed = _moves(M, counts)
        nv = day_violation(k[:, None] - KCAL[old] + KCAL, p[:, None] - PROT[old] + PROT)
        gain = np.where(allowed, cur[:, None] - nv, -np.inf)
        d, j = np.unravel_index(np.argmax(gain - 1e-3 * (RATE[old] - RATE)), gain.shape)
        if gain[d, j] <= 0:
            break
        apply(d, j, old[d, j])

    for _ in range(40):
        cost = COST[M].sum()
        if cost <= BUDGET:
            break
        k, p = KCAL[M].sum(1), PROT[M].sum(1)
        cur = day_violation(k, p)
        old, allowed = _moves(M, counts)
        nv = day_violation(k[:, None] - KCAL[old] + KCAL, p[:, None] - PROT[old] + PROT)
        saving = COST[old] - COST
        loss = RATE[old] - RATE
        ok = allowed & (saving > 0) & (nv <= cur[:, None])
        if not ok.any():
            break
        enough = ok & (cost - saving <= BUDGET)
        if enough.any():
            score = np.where(enough, 1e6 - loss, -np.inf)
        else:
            score = np.where(ok, saving / (np.maximum(loss, 0) + 1.0), -np.inf)
        d, j = np.unravel_index(np.argmax(score), score.shape)
        apply(d, j, old[d, j])
    return M.ravel()


def describe(g):
    ev = {k: float(v[0]) for k, v in evaluate(g).items()}
    M = np.asarray(g).reshape(N_DAYS, N_SLOTS)
    lines = ["| День | " + " | ".join(SLOTS) + " | ккал | белок, г | руб. |",
             "|" + "---|" * (N_SLOTS + 4)]
    for d in range(N_DAYS):
        k, p, c = KCAL[M[d]].sum(), PROT[M[d]].sum(), COST[M[d]].sum()
        flag = "" if day_violation(k, p) == 0 else " ⚠"
        lines.append(f"| {DAYS[d]} | " + " | ".join(NAMES[j] for j in M[d])
                     + f" | {k:.0f}{flag} | {p:.0f} | {c:.0f} |")
    counts = np.bincount(M.ravel(), minlength=N_DISHES)
    lines.append("")
    lines.append(f"Суммарный рейтинг: **{ev['rating']:.0f}** из {RATE[M].size * 10}; "
                 f"стоимость недели: **{ev['cost']:.0f}** руб. (бюджет {BUDGET:.0f}); "
                 f"различных блюд: {np.count_nonzero(counts)}; "
                 f"нарушение: {ev['viol']:.2f} (суточные нормы {ev['v_day']:.2f}, бюджет "
                 f"{ev['v_budget']:.2f}, повторы {ev['v_rep']:.0f}, соседние дубли {ev['v_adj']:.0f})"
                 + (" — **допустимо**" if ev["viol"] == 0 else " — **недопустимо**"))
    return "\n".join(lines)
