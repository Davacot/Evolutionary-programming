import argparse
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from baselines import greedy, random_feasible_search
from data import BUDGET, N_DISHES, NAMES, save_csv
from ga import GAConfig, run_ga
from model import describe, evaluate, random_genomes, repair

V = 20

CONFIGS = {
    "repair_day":      {},
    "penalty_day":     {"constraints": "penalty", "penalty": 30.0},
    "penalty_soft":    {"constraints": "penalty", "penalty": 10.0},
    "repair_onepoint": {"crossover": "onepoint"},
    "repair_noswap":   {"p_swap": 0.0},
}


def stats(values):
    v = np.asarray(values, dtype=float)
    return {"best": float(v.max()), "mean": float(v.mean()), "median": float(np.median(v)),
            "std": float(v.std(ddof=1)) if v.size > 1 else 0.0, "worst": float(v.min())}


def on_grid(hist, grid):
    e = np.asarray(hist["evals"], float)
    b = np.asarray(hist["best_feasible"], float)
    b = np.where(np.isfinite(b) & (b > -1e8), b, np.nan)
    idx = np.searchsorted(e, grid, side="right") - 1
    out = np.full(grid.shape, np.nan)
    ok = idx >= 0
    out[ok] = b[np.clip(idx[ok], 0, len(b) - 1)]
    return out


def examples(out):
    rng = np.random.default_rng(42)
    G = random_genomes(40, rng)
    ev = evaluate(G)
    bad = np.flatnonzero(ev["viol"] > 0)[:2]
    Gr = np.array([repair(g, rng) for g in G[:10]])
    evr = evaluate(Gr)
    good = np.flatnonzero(evr["viol"] == 0)[:2]
    parts = ["# Примеры решений\n"]
    for i, idx in enumerate(good, 1):
        parts.append(f"## Допустимое решение {i}\n\n{describe(Gr[idx])}\n")
    for i, idx in enumerate(bad, 1):
        parts.append(f"## Недопустимое решение {i}\n\n{describe(G[idx])}\n")
    path = os.path.join(out, "examples.md")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(parts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--evals", type=int, default=20_000)
    ap.add_argument("--seed0", type=int, default=1)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    save_csv()
    seeds = [args.seed0 + i for i in range(args.runs)]
    grid = np.linspace(200, args.evals, 120)

    methods = {}
    for name, over in CONFIGS.items():
        methods[name] = lambda s, over=over: run_ga(
            GAConfig(max_evals=args.evals, seed=s, **over))
    methods["random_repair"] = lambda s: random_feasible_search(args.evals, s, repaired=True)
    methods["random_raw"] = lambda s: random_feasible_search(args.evals, s, repaired=False)

    g0 = greedy()
    print(f"greedy rating={g0['rating']:.0f}")

    rows, curves, best_overall = [], {}, None
    for name, fn in methods.items():
        curves[name] = []
        for s in seeds:
            r = fn(s)
            rating = r["best_feasible_rating"]
            found = rating > -np.inf and r["best_feasible_g"] is not None
            if found:
                ev = evaluate(r["best_feasible_g"])
                cost = float(ev["cost"][0])
                viol = float(ev["viol"][0])
                gstr = " ".join(map(str, r["best_feasible_g"].tolist()))
            else:
                cost, viol, gstr, rating = "", "", "", float("nan")
            rows.append({"method": name, "seed": s,
                         "best_feasible_rating": rating if found else "",
                         "cost": cost, "viol": viol, "found_feasible": int(found),
                         "evals": r["evals"], "time_s": round(r["time"], 4),
                         "genome": gstr})
            curves[name].append(on_grid(r["history"], grid))
            if name == "repair_day" and found and (
                    best_overall is None or rating > best_overall[1]):
                best_overall = (s, rating, r["best_feasible_g"], cost)
        vals = [x["best_feasible_rating"] for x in rows
                if x["method"] == name and x["best_feasible_rating"] != ""]
        share = np.mean([x["found_feasible"] for x in rows if x["method"] == name])
        if vals:
            print(f"{name:16s} feas={share:.0%}  "
                  + "  ".join(f"{k}={v:.2f}" for k, v in stats(vals).items()))
        else:
            print(f"{name:16s} feas={share:.0%}  (нет допустимых)")

    with open(os.path.join(args.out, "runs.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    summary = []
    for name in methods:
        sub = [x for x in rows if x["method"] == name]
        vals = [float(x["best_feasible_rating"]) for x in sub if x["best_feasible_rating"] != ""]
        st = stats(vals) if vals else {k: "" for k in ("best", "mean", "median", "std", "worst")}
        summary.append({
            "method": name,
            **{k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in st.items()},
            "feasible_share": f"{np.mean([x['found_feasible'] for x in sub]):.2f}",
            "mean_time_s": f"{np.mean([x['time_s'] for x in sub]):.3f}",
            "evals": sub[0]["evals"],
        })
    with open(os.path.join(args.out, "summary.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)

    with open(os.path.join(args.out, "best_menu.md"), "w", encoding="utf-8") as fh:
        fh.write("# Лучшее меню (repair_day)\n\n")
        fh.write(f"seed = {best_overall[0]}, рейтинг = {best_overall[1]:.0f}, "
                 f"стоимость = {best_overall[3]:.0f} руб.\n\n")
        fh.write(describe(best_overall[2]))
        fh.write("\n\n# Жадная эвристика\n\n")
        fh.write(f"рейтинг = {g0['rating']:.0f}\n\n")
        fh.write(describe(g0["g"]))

    with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as fh:
        json.dump({
            "variant": V, "n_dishes": N_DISHES, "budget": BUDGET,
            "runs": args.runs, "seeds": seeds, "max_evals": args.evals,
            "base_config": GAConfig(max_evals=args.evals).as_dict(),
            "one_factor_changes": CONFIGS,
            "greedy_rating": g0["rating"],
            "best_repair_day": {
                "seed": best_overall[0], "rating": best_overall[1],
                "cost": best_overall[3],
                "genome": best_overall[2].tolist(),
                "dishes": [NAMES[int(j)] for j in best_overall[2]],
            },
        }, fh, ensure_ascii=False, indent=2)

    examples(args.out)
    plot_convergence(grid, curves, args.out)
    plot_boxplot(rows, list(methods), args.out)
    print("done ->", args.out)


def plot_convergence(grid, curves, out):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for name, cs in curves.items():
        arr = np.array(cs, dtype=float)
        if not np.isfinite(arr).any():
            continue
        with np.errstate(all="ignore"):
            med = np.nanmedian(arr, axis=0)
        ax.plot(grid, med, label=name,
                lw=2.4 if name == "repair_day" else 1.3,
                ls=":" if name.startswith("random") else "-")
    ax.axhline(greedy()["rating"], color="k", ls="--", lw=1, label="greedy")
    ax.set_xlabel("число вычислений фитнес-функции")
    ax.set_ylabel("медиана лучшего допустимого рейтинга")
    ax.set_title("Сходимость: меню на неделю, V=20")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "convergence.png"), dpi=130)
    plt.close(fig)


def plot_boxplot(rows, names, out):
    fig, ax = plt.subplots(figsize=(10, 5))
    data, labels = [], []
    for n in names:
        vals = [float(x["best_feasible_rating"]) for x in rows
                if x["method"] == n and x["best_feasible_rating"] != ""]
        if vals:
            data.append(vals)
            labels.append(n)
    ax.boxplot(data, tick_labels=labels)
    ax.axhline(greedy()["rating"], color="k", ls="--", lw=1, label="greedy")
    ax.set_ylabel("лучший допустимый рейтинг")
    ax.set_title("Итоги 20 запусков при бюджете 20 000 оценок")
    ax.grid(alpha=0.3, axis="y")
    ax.legend()
    plt.setp(ax.get_xticklabels(), rotation=18)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "boxplot.png"), dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
