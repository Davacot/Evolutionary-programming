import argparse
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from baselines import hill_climber, random_search
from ga import GAConfig, run_ga
from hgbat import LOWER, UPPER, hgbat, optimum

V = 20
D = 5 + (V % 6)

CONFIGS = {
    "base":         {},
    "no_restart":   {"restart_stall": 0},
    "fixed_sigma":  {"adaptive_sigma": False},
    "rank_sel":     {"selection": "rank"},
    "blx_cross":    {"crossover": "blx"},
    "pop50":        {"pop_size": 50},
    "pop200":       {"pop_size": 200},
}


def stats(values):
    v = np.asarray(values)
    return {"best": v.min(), "mean": v.mean(), "median": np.median(v),
            "std": v.std(ddof=1), "worst": v.max()}


def on_grid(hist, grid):
    e, b = np.asarray(hist["evals"]), np.asarray(hist["best"])
    idx = np.searchsorted(e, grid, side="right") - 1
    return np.where(idx >= 0, b[np.clip(idx, 0, None)], np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--evals", type=int, default=70_000)
    ap.add_argument("--seed0", type=int, default=1, help="seed i-го запуска = seed0 + i")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    seeds = [args.seed0 + i for i in range(args.runs)]
    grid = np.linspace(1000, args.evals, 140)

    methods = {}
    for name, over in CONFIGS.items():
        methods[name] = lambda s, over=over: run_ga(
            hgbat, LOWER, UPPER, D, GAConfig(max_evals=args.evals, seed=s, **over))
    methods["random_search"] = lambda s: random_search(hgbat, LOWER, UPPER, D, args.evals, s)
    methods["hill_climber"] = lambda s: hill_climber(hgbat, LOWER, UPPER, D, args.evals, s)

    rows, curves, best_overall = [], {}, None
    for name, fn in methods.items():
        curves[name] = []
        for s in seeds:
            r = fn(s)
            dist = float(np.linalg.norm(r["best_x"] - optimum(D)))
            rows.append({"method": name, "seed": s, "best_f": r["best_f"], "dist_to_opt": dist,
                         "evals": r["evals"], "restarts": r.get("restarts", ""),
                         "time_s": round(r["time"], 4),
                         "best_x": " ".join(f"{x:.6f}" for x in r["best_x"])})
            curves[name].append(on_grid(r["history"], grid))
            if name == "base" and (best_overall is None or r["best_f"] < best_overall[1]):
                best_overall = (s, r["best_f"], r["best_x"])
        vals = [x["best_f"] for x in rows if x["method"] == name]
        print(f"{name:14s} " + "  ".join(f"{k}={v:.4g}" for k, v in stats(vals).items()))

    with open(os.path.join(args.out, "runs.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    summary = []
    for name in methods:
        sub = [x for x in rows if x["method"] == name]
        st = stats([x["best_f"] for x in sub])
        summary.append({"method": name, **{k: f"{v:.6g}" for k, v in st.items()},
                        "mean_dist_to_opt": f"{np.mean([x['dist_to_opt'] for x in sub]):.4g}",
                        "mean_time_s": f"{np.mean([x['time_s'] for x in sub]):.3f}",
                        "evals": sub[0]["evals"]})
    with open(os.path.join(args.out, "summary.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)

    with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as fh:
        json.dump({"variant": V, "d": D, "bounds": [LOWER, UPPER], "runs": args.runs,
                   "seeds": seeds, "max_evals": args.evals,
                   "base_config": GAConfig(max_evals=args.evals).as_dict(),
                   "one_factor_changes": CONFIGS,
                   "best_base_run": {"seed": best_overall[0], "f": best_overall[1],
                                     "x": best_overall[2].tolist()}},
                  fh, ensure_ascii=False, indent=2)

    plot_convergence(grid, curves, args.out)
    plot_boxplot(rows, list(methods), args.out)
    plot_landscape(args.out)


def plot_convergence(grid, curves, out):
    c = np.array(curves["base"])
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.fill_between(grid, c.min(0), c.max(0), alpha=0.25, label="min–max по 20 запускам")
    ax.plot(grid, c.mean(0), label="среднее")
    ax.plot(grid, np.median(c, 0), "--", label="медиана")
    ax.set_yscale("log")
    ax.set_xlabel("число вычислений f")
    ax.set_ylabel("лучшее найденное f (log)")
    ax.set_title(f"ГА (base) на HGBat, d={D}")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out, "convergence_base.png"), dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    for name, cs in curves.items():
        ax.plot(grid, np.median(np.array(cs), 0), label=name,
                lw=2.5 if name == "base" else 1.3,
                ls=":" if name in ("random_search", "hill_climber") else "-")
    ax.set_yscale("log")
    ax.set_xlabel("число вычислений f")
    ax.set_ylabel("медиана лучшего f по запускам (log)")
    ax.set_title("Сравнение конфигураций и базовых методов")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "convergence_compare.png"), dpi=130)
    plt.close(fig)


def plot_boxplot(rows, names, out):
    fig, ax = plt.subplots(figsize=(10, 5))
    data = [[x["best_f"] for x in rows if x["method"] == n] for n in names]
    ax.boxplot(data, tick_labels=names)
    ax.set_yscale("log")
    ax.set_ylabel("итоговое лучшее f (log)")
    ax.set_title("Итоговые значения за 20 запусков при равном бюджете")
    ax.grid(alpha=0.3, axis="y")
    plt.setp(ax.get_xticklabels(), rotation=20)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "boxplot.png"), dpi=130)
    plt.close(fig)


def plot_landscape(out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, r in zip(axes, (15, 2.5)):
        g = np.linspace(-r, r, 400)
        X, Y = np.meshgrid(g, g)
        Z = hgbat(np.column_stack([X.ravel(), Y.ravel()])).reshape(X.shape)
        cs = ax.contourf(X, Y, np.log10(Z + 1e-3), levels=40, cmap="viridis")
        ax.plot(-1, -1, "r*", ms=12)
        ax.set_title(f"log10 f, d=2, [-{r}, {r}]²")
        fig.colorbar(cs, ax=ax)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "landscape_d2.png"), dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
