import os

import numpy as np
import pytest
import torch

from snakelab.agent import load_agent
from snakelab.config import HParams
from snakelab.env import SnakeEnv
from snakelab.evaluate import agent_policy, random_policy, run_episodes
from snakelab.ppo import PPOAgent, compute_gae
from snakelab.train import train


def small_hp(**kw):
    base = dict(learn_start=64, batch_size=32, buffer_size=1000, episodes=3, ckpt_every=1,
                ppo_rollout_steps=32, ppo_minibatch_size=16, ppo_epochs=2)
    base.update(kw)
    return HParams(**base)


def fill_rollout(agent, n, seed=0):
    env = SnakeEnv(seed=seed)
    s = env.reset()
    results = []
    for _ in range(n):
        a = agent.act(s)
        s2, r, done, _ = env.step(a)
        agent.remember(s, a, r, s2, done)
        results.append(agent.learn())
        s = env.reset() if done else s2
    return results


# 1. GAE -------------------------------------------------------------------
def test_compute_gae_hand_example():
    rewards, values, dones = [1.0, 0.0, 2.0], [0.5, 0.2, 0.1], [False, True, False]
    adv, ret = compute_gae(rewards, values, dones, last_value=0.4, gamma=0.9, lam=0.8)
    # t=2: 2 + .9*.4 - .1 = 2.26 (bootstrapped); t=1: done -> 0 - .2 = -.2
    # t=0: delta = 1 + .9*.2 - .5 = .68; adv = .68 + .72*(-.2) = .536
    np.testing.assert_allclose(adv, [0.536, -0.2, 2.26], atol=1e-6)
    np.testing.assert_allclose(ret, [1.036, 0.0, 2.36], atol=1e-6)


def test_compute_gae_lambda_one_is_mc_minus_values():
    rng = np.random.default_rng(0)
    rewards = rng.normal(size=8).tolist()
    values = rng.normal(size=8).tolist()
    dones = [False, False, True, False, False, False, True, False]
    gamma, last_v = 0.95, 0.7
    adv, ret = compute_gae(rewards, values, dones, last_v, gamma, 1.0)
    g, mc = last_v, np.zeros(8)
    for t in reversed(range(8)):
        g = rewards[t] + gamma * g * (0.0 if dones[t] else 1.0)
        mc[t] = g
    np.testing.assert_allclose(adv, mc - np.array(values), atol=1e-5)
    np.testing.assert_allclose(ret, mc, atol=1e-5)


# 2. learn() gating ---------------------------------------------------------
def test_learn_waits_for_full_rollout_then_clears():
    hp = small_hp()
    agent = PPOAgent(hp, seed=0)
    res = fill_rollout(agent, hp.ppo_rollout_steps)
    assert all(r is None for r in res[:-1])
    assert isinstance(res[-1], float) and np.isfinite(res[-1])
    assert len(agent._states) == 0
    assert agent.learn() is None
    assert agent.learn_episode() is None  # empty buffer -> nothing to flush


# 3. Clipped update sanity ---------------------------------------------------
def test_update_changes_params_and_ratio_bounded():
    hp = small_hp(ppo_rollout_steps=64, ppo_epochs=4)
    agent = PPOAgent(hp, seed=1)
    fill_rollout(agent, hp.ppo_rollout_steps - 1, seed=1)
    states = torch.as_tensor(np.asarray(agent._states))
    actions = torch.as_tensor(agent._actions)
    old_lp = torch.as_tensor(agent._logprobs)
    before = [p.detach().clone() for p in agent.policy.parameters()]
    env = SnakeEnv(seed=99)
    s = env.reset()
    a = agent.act(s)
    s2, r, d, _ = env.step(a)
    agent.remember(s, a, r, s2, d)
    assert agent.learn() is not None
    after = list(agent.policy.parameters())
    assert any(not torch.equal(b, a_) for b, a_ in zip(before, after))
    with torch.no_grad():
        logits, _ = agent.policy(states)
        lp = torch.distributions.Categorical(logits=logits).log_prob(actions)
    ratio = torch.exp(lp - old_lp)
    assert torch.isfinite(ratio).all()
    assert ratio.max() < 2.0 and ratio.min() > 0.5


# 4. act ---------------------------------------------------------------------
def test_greedy_and_sampled_act():
    agent = PPOAgent(small_hp(), seed=0)
    s = SnakeEnv(seed=0).get_state()
    assert agent.act(s, epsilon=0) == int(np.argmax(agent.q_values(s)))
    assert all(agent.act(s) in range(3) for _ in range(50))


# 5. save/load + checkpoint evaluation -----------------------------------------
def test_save_load_roundtrip(tmp_path):
    agent = PPOAgent(small_hp(), seed=3)
    fill_rollout(agent, 32)
    p = tmp_path / "ppo.pt"
    agent.save(str(p), episode=7)
    ck = torch.load(p, weights_only=False)
    ck["hp"]["some_future_key"] = 1
    torch.save(ck, p)
    loaded = PPOAgent.load(str(p))
    s = SnakeEnv(seed=5).get_state()
    np.testing.assert_array_equal(agent.q_values(s), loaded.q_values(s))
    assert loaded.loaded_episode == 7


def test_train_checkpoint_loads_and_evaluates(tmp_path):
    hp = small_hp(episodes=2)
    train("ppo", seed=0, hp=hp, out_dir=str(tmp_path))
    ck = tmp_path / "checkpoints" / "ep0002.pt"
    assert ck.exists() and (tmp_path / "final.pt").exists()
    agent = load_agent(str(ck))
    assert isinstance(agent, PPOAgent)
    eps = run_episodes(agent_policy(agent), n_episodes=3, base_seed=123)
    assert len(eps) == 3 and all(e["score"] >= 0 for e in eps)


# 6. Reproducible comparison -------------------------------------------------
@pytest.mark.parametrize("variant", ["dqn", "double", "ppo"])
def test_training_reproducible(variant):
    hp = small_hp(episodes=3)
    _, rows1 = train(variant, seed=0, hp=hp)
    _, rows2 = train(variant, seed=0, hp=hp)
    assert rows1 == rows2


def test_eval_deterministic_across_policies():
    hp = small_hp(episodes=2)
    agents = {v: train(v, seed=0, hp=hp)[0] for v in ("dqn", "double", "ppo")}

    def evaluate_all():
        out = {v: run_episodes(agent_policy(a), n_episodes=5, base_seed=500) for v, a in agents.items()}
        out["random"] = run_episodes(random_policy(0), n_episodes=5, base_seed=500)
        return out

    first, second = evaluate_all(), evaluate_all()
    assert first == second
    for res in first.values():
        assert [e["episode"] for e in res] == list(range(5))
    # identical env seeds: the first observation for seed base+i is the same for every policy
    env = SnakeEnv()
    s_a = env.reset(seed=500)
    s_b = SnakeEnv().reset(seed=500)
    np.testing.assert_array_equal(s_a, s_b)
