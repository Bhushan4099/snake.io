"""Statistics helpers and the all-policy comparison."""
import math

import numpy as np
import pytest

from snakelab.stats import exact_permutation_test, mann_whitney_u, bootstrap_ci, holm


def test_permutation_test_exact_small_case():
    # 6 values split 3/3: 20 splits; only the observed split and its mirror are as extreme.
    diff, p = exact_permutation_test([1, 2, 3], [4, 5, 6])
    assert diff == -3.0
    assert p == pytest.approx(2 / 20)


def test_permutation_test_identical_groups():
    _, p = exact_permutation_test([5, 5, 5], [5, 5, 5])
    assert p == 1.0


def test_permutation_min_p_with_five_seeds():
    _, p = exact_permutation_test([10, 11, 12, 13, 14], [0, 1, 2, 3, 4])
    assert p == pytest.approx(2 / math.comb(10, 5))


def test_mann_whitney_known_values():
    # No ties: U = 0, mu = 4.5, var = 3*3*7/12 = 5.25.
    r = mann_whitney_u([1, 2, 3], [4, 5, 6])
    assert r["u"] == 0.0 and r["a12"] == 0.0
    assert r["z"] == pytest.approx(-4.5 / math.sqrt(5.25))
    assert r["p"] == pytest.approx(math.erfc(abs(r["z"]) / math.sqrt(2)))


def test_mann_whitney_ties_and_symmetry():
    a, b = [0, 0, 1, 2, 2], [0, 1, 1, 3]
    r1, r2 = mann_whitney_u(a, b), mann_whitney_u(b, a)
    assert r1["p"] == pytest.approx(r2["p"])
    assert r1["a12"] + r2["a12"] == pytest.approx(1.0)
    # A12 equals the direct pairwise definition with ties counted as half.
    direct = np.mean([(x > y) + 0.5 * (x == y) for x in a for y in b])
    assert r1["a12"] == pytest.approx(direct)


def test_mann_whitney_all_equal():
    assert mann_whitney_u([1, 1], [1, 1])["p"] == 1.0


def test_bootstrap_ci_contains_mean_and_is_deterministic():
    x = np.arange(100, dtype=float)
    lo, hi = bootstrap_ci(x, seed=3)
    assert lo < x.mean() < hi
    assert bootstrap_ci(x, seed=3) == (lo, hi)


def test_holm_known_values():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])


def _tiny_runs(tmp_path):
    from snakelab.agent import DQNAgent
    from snakelab.ppo import PPOAgent
    from snakelab.config import HParams
    for v in ("dqn", "double", "ppo"):
        for s in (0, 1):
            d = tmp_path / f"{v}_seed{s}"
            d.mkdir()
            a = PPOAgent(HParams(), seed=s) if v == "ppo" else DQNAgent(v, HParams(), seed=s)
            a.save(str(d / "final.pt"), 0)
    return str(tmp_path)


def test_extended_eval_run_outputs_and_same_games(tmp_path):
    from snakelab.extended_eval import run
    root = tmp_path / "runs"
    root.mkdir()
    runs = _tiny_runs(root)
    out = tmp_path / "ext"
    summary, rows, md = run(str(out), runs_dir=runs, seeds=(0, 1), n_games=4, workers=1)
    assert set(summary) == {"random", "dqn", "double", "ppo"}
    assert len(rows) == 6 and all("p_perm_holm" in r and "p_mw_holm" in r for r in rows)
    assert all(s["n_games"] == 8 for s in summary.values())
    for f in ("games.csv", "summary.json", "extended_eval.md"):
        assert (out / f).exists()
    assert "Pairwise comparisons" in md
    # Re-running gives identical results (fixed eval seeds, greedy policies, seeded random).
    summary2, _, _ = run(str(out), runs_dir=runs, seeds=(0, 1), n_games=4, workers=1)
    assert summary2 == summary


def test_ui_eval_all_task(tmp_path):
    from snakelab import ui
    runs = _tiny_runs(tmp_path)
    st = {"lines": [], "stop": False}
    ui.task_eval_all(st, n=3, runs_dir=runs)
    text = "\n".join(st["lines"])
    for name in ("Random", "DQN", "Double DQN", "PPO", "Mann-Whitney"):
        assert name in text
    st2 = {"lines": [], "stop": False}
    ui.task_eval_all(st2, n=3, runs_dir=str(tmp_path / "empty"))
    assert st2["lines"][0].startswith("Missing checkpoints")


def test_cli_evaluate_all(tmp_path, capsys):
    from snakelab.cli import main
    root = tmp_path / "runs"
    root.mkdir()
    _tiny_runs(root)
    import snakelab.extended_eval as ee
    orig = ee.run
    ee.run = lambda out, seeds, n_games, workers: orig(out, runs_dir=str(root), seeds=seeds,
                                                        n_games=n_games, workers=workers)
    try:
        main(["evaluate", "--all", "--games", "2", "--seeds", "2", "--workers", "1",
              "--out", str(tmp_path / "o")])
    finally:
        ee.run = orig
    assert "Pairwise comparisons" in capsys.readouterr().out
