"""Headless Pygame smoke tests (SDL dummy driver). These do NOT verify the visuals."""
import pygame
import pytest
from snakelab import ui


def test_manual_and_menu_open_step_close():
    sc = ui.Screen()
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_UP))
    assert ui.run_manual(max_frames=10, screen=sc) == "done"
    ui.run_menu(max_frames=5, screen=sc)
    pygame.quit()


def test_autoplay_with_checkpoint(tmp_path):
    from snakelab.agent import DQNAgent
    from snakelab.config import HParams
    p = tmp_path / "c.pt"
    DQNAgent("dqn", HParams(), seed=0).save(str(p), 0)
    sc = ui.Screen()
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_EQUALS))
    assert ui.run_autoplay(str(p), max_frames=30, screen=sc) == "done"
    pygame.quit()


def test_autoplay_missing_checkpoint_shows_message(tmp_path):
    sc = ui.Screen()
    assert ui.run_autoplay(str(tmp_path / "nope.pt"), max_frames=3, screen=sc) == "done"
    pygame.quit()


def test_random_baseline_task_screen():
    sc = ui.Screen()
    assert ui.run_task_screen("Random Baseline", ui.task_random, max_frames=3, screen=sc) == "done"
    pygame.quit()


@pytest.mark.parametrize("variant", ["dqn", "double", "ppo"])
def test_autoplay_each_policy(tmp_path, variant):
    from snakelab.agent import DQNAgent
    from snakelab.ppo import PPOAgent
    from snakelab.config import HParams
    p = tmp_path / f"{variant}.pt"
    agent = PPOAgent(HParams(), seed=0) if variant == "ppo" else DQNAgent(variant, HParams(), seed=0)
    agent.save(str(p), 0)
    sc = ui.Screen()
    assert ui.run_autoplay(str(p), max_frames=10, screen=sc) == "done"
    pygame.quit()


def test_menu_policy_selector_cycles():
    sc = ui.Screen()
    # Policy row is selected first: RIGHT twice -> PPO, then LEFT once -> Double DQN.
    for k in (pygame.K_RIGHT, pygame.K_RIGHT, pygame.K_LEFT):
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=k))
    assert ui.run_menu(max_frames=3, screen=sc) == "double"
    # LEFT/RIGHT on another row must not change the policy.
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_DOWN))
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RIGHT))
    assert ui.run_menu(max_frames=3, screen=sc, policy="ppo") == "ppo"
    pygame.quit()


def test_menu_labels_follow_policy():
    labels = ui.menu_labels("ppo")
    assert labels["train"] == "Train PPO" and labels["eval"] == "Evaluate PPO"
    import os
    assert ui.ckpt_for("double") == os.path.join("results", "runs", "double_seed0", "final.pt")


@pytest.mark.parametrize("variant", ["dqn", "double", "ppo"])
def test_train_and_eval_tasks_each_policy(tmp_path, variant):
    from snakelab.config import HParams
    hp = HParams(episodes=2, ckpt_every=1, learn_start=8, batch_size=8,
                 ppo_rollout_steps=16, ppo_minibatch_size=8, ppo_epochs=1)
    state = {"lines": [], "stop": False}
    ui.make_train_task(variant, hp=hp, out_dir=str(tmp_path))(state)
    assert (tmp_path / "final.pt").exists()
    assert state["lines"][-1].startswith("done.")
    ev = {"lines": [], "stop": False}
    ui.make_eval_task(variant, checkpoint=str(tmp_path / "final.pt"), n=3)(ev)
    assert any(ln.startswith(ui.POLICY_NAMES[variant]) for ln in ev["lines"])
    assert any(ln.startswith("Random") for ln in ev["lines"])
