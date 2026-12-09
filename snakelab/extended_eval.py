"""Extended evaluation of the trained final models, with significance tests.

Uses the existing results/runs/<policy>_seed<s>/final.pt models (no retraining) and plays
N games per (policy, seed) on a fresh block of env seeds, EXTENDED_SEED_BASE + i, which
does not overlap the headline evaluation games (EVAL_SEED_BASE + 0..99) or any games
used while choosing PPO settings. Every policy, including the random baseline, plays
the same seeded games.

Statistics, for every pair of policies:
  * seed level (the unit of replication, n = number of training seeds): difference of
    seed means and an exact two-sided permutation test;
  * game level (all pooled games): Mann-Whitney U (two-sided) and the Vargha-Delaney
    A12 effect size. Games from the same trained model are not independent, so the
    seed-level test is the primary one;
  * Holm-Bonferroni correction over all pairs, separately for each test.
"""
import csv
import itertools
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import plots
from .evaluate import run_episodes, agent_policy, random_policy, summarize
from .stats import exact_permutation_test, mann_whitney_u, bootstrap_ci, holm

EXTENDED_SEED_BASE = 2_000_000
POLICIES = ["random", "dqn", "double", "ppo"]


def _job(args):
    policy, seed, runs_dir, n_games, base = args
    import torch
    torch.set_num_threads(1)
    if policy == "random":
        pol = random_policy(seed=seed)
    else:
        from .agent import load_agent
        pol = agent_policy(load_agent(os.path.join(runs_dir, f"{policy}_seed{seed}", "final.pt"), seed=seed))
    t0 = time.time()
    eps = run_episodes(pol, n_games, base_seed=base)
    return policy, seed, eps, time.time() - t0


def evaluate_extended(runs_dir="results/runs", seeds=(0, 1, 2, 3, 4), n_games=1000,
                      workers=4, base_seed=EXTENDED_SEED_BASE, policies=POLICIES):
    """Returns {policy: {seed: [episode dicts]}}."""
    jobs = [(p, s, runs_dir, n_games, base_seed) for p in policies for s in seeds]
    out = {p: {} for p in policies}
    if workers <= 1:
        results = map(_job, jobs)
    else:
        ex = ProcessPoolExecutor(max_workers=workers)
        results = ex.map(_job, jobs)
    for p, s, eps, dt in results:
        out[p][s] = eps
        print(f"[extended eval] {p:6s} seed {s}: mean {np.mean([e['score'] for e in eps]):.2f} ({dt:.0f}s)", flush=True)
    if workers > 1:
        ex.shutdown()
    return out


def analyse(games, seeds):
    """Summary per policy plus pairwise tests. `games` = {policy: {seed: [episodes]}}."""
    policies = list(games)
    summary = {}
    for p in policies:
        pooled = [e for s in seeds for e in games[p][s]]
        sm = summarize(pooled)
        seed_means = [float(np.mean([e["score"] for e in games[p][s]])) for s in seeds]
        scores = np.array([e["score"] for e in pooled], dtype=float)
        lo, hi = bootstrap_ci(scores, seed=0)
        summary[p] = {
            "seed_means": [round(m, 3) for m in seed_means],
            "mean_of_seed_means": float(np.mean(seed_means)),
            "std_across_seeds": float(np.std(seed_means, ddof=1)) if len(seeds) > 1 else 0.0,
            "pooled_mean": sm["mean_score"], "pooled_ci95": [lo, hi],
            "median": sm["median_score"], "max": sm["max_score"],
            "mean_steps": sm["mean_steps"], "causes": sm["causes"], "n_games": sm["n"],
        }
    pairs = list(itertools.combinations(policies, 2))
    rows = []
    for a, b in pairs:
        diff, p_perm = exact_permutation_test(summary[a]["seed_means"], summary[b]["seed_means"])
        sa = [e["score"] for s in seeds for e in games[a][s]]
        sb = [e["score"] for s in seeds for e in games[b][s]]
        mw = mann_whitney_u(sa, sb)
        rows.append({"a": a, "b": b, "diff_seed_means": diff, "p_perm": p_perm,
                     "p_mw": mw["p"], "z_mw": mw["z"], "a12": mw["a12"]})
    for key in ("p_perm", "p_mw"):
        for r, adj in zip(rows, holm([r[key] for r in rows])):
            r[key + "_holm"] = adj
    return summary, rows


def _fmt_p(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def to_markdown(summary, rows, meta):
    n_seeds, n_games = meta["n_seeds"], meta["n_games"]
    L = [f"Extended evaluation: final models, {n_seeds} seeds x {n_games} games per seed "
         f"(env seeds {meta['base_seed']}..{meta['base_seed'] + n_games - 1}, identical for every policy, "
         f"disjoint from the headline evaluation games).", "",
         "| Policy | Mean of seed means | Std across seeds | Pooled mean [95% bootstrap CI] | Median | Max | Mean steps | Deaths: body / wall / starved |",
         "|---|---|---|---|---|---|---|---|"]
    for p, s in summary.items():
        c = s["causes"]
        L.append(f"| {plots.LABELS[p]} | {s['mean_of_seed_means']:.2f} | {s['std_across_seeds']:.2f} | "
                 f"{s['pooled_mean']:.2f} [{s['pooled_ci95'][0]:.2f}, {s['pooled_ci95'][1]:.2f}] | "
                 f"{s['median']:.1f} | {s['max']} | {s['mean_steps']:.0f} | "
                 f"{c.get('body', 0)} / {c.get('wall', 0)} / {c.get('starved', 0)} |")
    L += ["", "Pairwise comparisons (Holm-corrected over the pairs; two-sided):", "",
          "| A vs B | Diff of seed means (A-B) | Exact permutation p (seeds) | Holm | Mann-Whitney p (games) | Holm | A12 = P(A > B) |",
          "|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {plots.LABELS[r['a']]} vs {plots.LABELS[r['b']]} | {r['diff_seed_means']:+.2f} | "
                 f"{_fmt_p(r['p_perm'])} | {_fmt_p(r['p_perm_holm'])} | {_fmt_p(r['p_mw'])} | "
                 f"{_fmt_p(r['p_mw_holm'])} | {r['a12']:.3f} |")
    min_p = 2 / math.comb(2 * n_seeds, n_seeds)
    L += ["", f"_With {n_seeds} seeds per policy, the smallest possible exact permutation p is {min_p:.4f}. "
          "The game-level test treats games from one trained model as independent, so its p-values are optimistic._"]
    return "\n".join(L)


def run(out="results/extended_eval", runs_dir="results/runs", seeds=(0, 1, 2, 3, 4),
        n_games=1000, workers=4, base_seed=EXTENDED_SEED_BASE):
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    games = evaluate_extended(runs_dir, seeds, n_games, workers, base_seed)
    summary, rows = analyse(games, list(seeds))
    meta = {"n_seeds": len(seeds), "seeds": list(seeds), "n_games": n_games, "base_seed": base_seed,
            "runs_dir": runs_dir, "seconds": round(time.time() - t0, 1)}
    with open(os.path.join(out, "games.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["policy", "seed", "episode", "score", "steps", "cause"])
        w.writeheader()
        for p in games:
            for s in seeds:
                for e in games[p][s]:
                    w.writerow({"policy": p, "seed": s, **e})
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump({"meta": meta, "summary": summary, "pairwise": rows}, f, indent=2)
    md = to_markdown(summary, rows, meta)
    with open(os.path.join(out, "extended_eval.md"), "w", encoding="utf-8") as f:
        f.write(md + "\n")
    return summary, rows, md
