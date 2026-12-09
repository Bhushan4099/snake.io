"""Proximal Policy Optimization (PPO-Clip) actor-critic agent.

Algorithm (Schulman et al. 2017), discrete actions:
  * collect a fixed-length on-policy rollout of `ppo_rollout_steps` transitions
    (may span several episodes; the final state is bootstrapped with V(s_T)
    unless it is terminal),
  * advantages by GAE(gamma, lambda) (Schulman et al. 2016), value targets
    R_t = A_t + V_old(s_t),
  * `ppo_epochs` passes of shuffled minibatches minimising
        -min(r A, clip(r, 1-eps, 1+eps) A) + c_v (V - R)^2 - c_e H[pi],
    with r = pi_new(a|s) / pi_old(a|s) and per-rollout normalised advantages.
Evaluation uses the greedy (argmax) action, matching the epsilon=0 DQN protocol.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import HParams, N_ACTIONS, N_FEATURES


def _ortho(layer, gain):
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.zeros_(layer.bias)
    return layer


class ActorCritic(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.shared = nn.Sequential(
            _ortho(nn.Linear(N_FEATURES, hidden), np.sqrt(2)), nn.Tanh(),
            _ortho(nn.Linear(hidden, hidden), np.sqrt(2)), nn.Tanh(),
        )
        # Small actor gain -> near-uniform initial policy; unit gain for critic.
        self.actor = _ortho(nn.Linear(hidden, N_ACTIONS), 0.01)
        self.critic = _ortho(nn.Linear(hidden, 1), 1.0)

    def forward(self, x):
        h = self.shared(x)
        return self.actor(h), self.critic(h).squeeze(-1)


def compute_gae(rewards, values, dones, last_value, gamma, lam):
    """GAE over a rollout. `dones[t]` marks that transition t ended its episode,
    so no value is bootstrapped across that boundary. Returns (advantages, returns)."""
    n = len(rewards)
    adv = np.zeros(n, dtype=np.float32)
    gae = 0.0
    for t in reversed(range(n)):
        next_v = last_value if t == n - 1 else values[t + 1]
        nonterm = 0.0 if dones[t] else 1.0
        delta = rewards[t] + gamma * next_v * nonterm - values[t]
        gae = delta + gamma * lam * nonterm * gae
        adv[t] = gae
    return adv, adv + np.asarray(values, dtype=np.float32)


class PPOAgent:
    variant = "ppo"

    def __init__(self, hp=None, seed=0):
        self.hp = hp or HParams()
        self.epsilon = 0.0
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.policy = ActorCritic(self.hp.hidden)
        self.opt = torch.optim.Adam(self.policy.parameters(), lr=self.hp.ppo_lr, eps=1e-5)
        self._reset_buffer()

    def _reset_buffer(self):
        self._states, self._actions, self._rewards = [], [], []
        self._values, self._logprobs, self._dones = [], [], []
        self._last_next_state = None

    @torch.no_grad()
    def q_values(self, state):
        """Action logits (named for UI compatibility with the DQN agent)."""
        x = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)
        logits, _ = self.policy(x)
        return logits[0].numpy()

    @torch.no_grad()
    def act(self, state, epsilon=None):
        """Sample from pi during training; greedy argmax when epsilon == 0 (evaluation)."""
        x = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)
        logits, _ = self.policy(x)
        if epsilon is not None and epsilon == 0:
            return int(logits.argmax(dim=-1).item())
        return int(torch.distributions.Categorical(logits=logits).sample().item())

    @torch.no_grad()
    def remember(self, state, action, reward, next_state, done):
        x = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)
        logits, value = self.policy(x)
        logprob = torch.distributions.Categorical(logits=logits).log_prob(torch.tensor([action]))
        self._states.append(np.asarray(state, dtype=np.float32))
        self._actions.append(int(action))
        self._rewards.append(float(reward))
        self._values.append(float(value.item()))
        self._logprobs.append(float(logprob.item()))
        self._dones.append(bool(done))
        self._last_next_state = np.asarray(next_state, dtype=np.float32)

    def learn(self):
        """Called every env step; runs a PPO update once the rollout is full."""
        if len(self._states) < self.hp.ppo_rollout_steps:
            return None
        return self._update()

    def learn_episode(self):
        """Flush whatever is in the rollout (used at the end of training)."""
        return self._update() if self._states else None

    def _update(self):
        hp = self.hp
        if self._dones[-1]:
            last_value = 0.0
        else:
            with torch.no_grad():
                _, v = self.policy(torch.as_tensor(self._last_next_state).unsqueeze(0))
            last_value = float(v.item())
        adv, ret = compute_gae(self._rewards, self._values, self._dones, last_value,
                               hp.gamma, hp.ppo_gae_lambda)
        states = torch.as_tensor(np.asarray(self._states), dtype=torch.float32)
        actions = torch.as_tensor(self._actions, dtype=torch.long)
        old_logprobs = torch.as_tensor(self._logprobs, dtype=torch.float32)
        adv_t = torch.as_tensor(adv)
        ret_t = torch.as_tensor(ret)
        if len(adv_t) > 1:
            adv_t = (adv_t - adv_t.mean()) / (adv_t.std(unbiased=False) + 1e-8)

        losses = []
        size = len(states)
        mb = min(hp.ppo_minibatch_size, size)
        for _ in range(hp.ppo_epochs):
            order = self.rng.permutation(size)
            for start in range(0, size, mb):
                idx = torch.as_tensor(order[start:start + mb], dtype=torch.long)
                logits, values = self.policy(states[idx])
                dist = torch.distributions.Categorical(logits=logits)
                ratio = torch.exp(dist.log_prob(actions[idx]) - old_logprobs[idx])
                a = adv_t[idx]
                policy_loss = -torch.min(ratio * a,
                                         torch.clamp(ratio, 1 - hp.ppo_clip, 1 + hp.ppo_clip) * a).mean()
                value_loss = F.mse_loss(values, ret_t[idx])
                entropy = dist.entropy().mean()
                loss = policy_loss + hp.ppo_value_coef * value_loss - hp.ppo_entropy_coef * entropy
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), hp.ppo_max_grad_norm)
                self.opt.step()
                losses.append(float(loss.item()))
        self._reset_buffer()
        return float(np.mean(losses))

    def decay_epsilon(self):
        return None

    def save(self, path, episode=None):
        torch.save({"model": self.policy.state_dict(), "variant": "ppo",
                    "hp": self.hp.to_dict(), "episode": episode,
                    "epsilon": 0.0}, path)

    @classmethod
    def load(cls, path, seed=0):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        known = HParams.__dataclass_fields__
        hp = HParams(**{k: v for k, v in ck["hp"].items() if k in known})
        agent = cls(hp, seed=seed)
        agent.policy.load_state_dict(ck["model"])
        agent.policy.eval()
        agent.loaded_episode = ck.get("episode")
        return agent
