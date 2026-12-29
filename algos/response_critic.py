"""An independent attacker-value learner, with no team actor or team statistics."""

from copy import deepcopy

import torch

from algos.mappo import Critic, ValueNorm, fit_critic
from utils.robust_training import compute_advantages


class ResponseCritic:
    def __init__(self, state_dim: int, cfg: dict, device):
        self.state_dim, self.cfg = state_dim, deepcopy(cfg)
        self.average_mode = cfg["name"] == "avg_reward_mappo"
        self.critic = Critic(state_dim, cfg["hidden"]).to(device)
        self.value_norm = ValueNorm(cfg["value_norm"]).to(device)
        self.optimizer = torch.optim.Adam(self.critic.parameters(), lr=cfg["lr"], eps=cfg["adam_eps"])
        if self.average_mode:
            self.average_reward = torch.zeros((), device=device)
            self.average_value = torch.zeros((), device=device)

    def value(self, obs):
        return self.value_norm.denormalize(self.critic(obs.flatten(-2)))

    @torch.no_grad()
    def prepare_update(self, rollout):
        # This is attacker's own -reward value, not the frozen team's -advantage.
        if self.average_mode:
            alpha = self.cfg["average_reward_alpha"]
            self.average_reward.lerp_(-rollout["reward_raw"].mean(), alpha)
            self.average_value.lerp_(rollout["value"].mean(), alpha)
        adv, returns = compute_advantages(
            rollout, self.cfg, reward_sign=-1.0,
            average_reward=self.average_reward if self.average_mode else None,
        )
        returns = returns.flatten().detach().clone()
        self.value_norm.update(returns)
        target = self.value_norm.normalize(returns)
        if self.average_mode:
            shift = self.average_value.clone()
            if self.value_norm.enabled:
                _, std = self.value_norm._stats()
                shift = shift / std
            target = target - self.cfg["value_constraint_nu"] * shift
        return adv.flatten().detach().clone(), {
            "state": rollout["obs"].flatten(0, 1).flatten(-2).detach().clone(),
            "returns": returns, "target": target,
        }

    def update(self, batch):
        return fit_critic(self.critic, self.optimizer, batch, self.cfg)

    def state_dict(self):
        state = {
            "learner_type": self.cfg["name"], "reward_sign": -1.0, "state_dim": self.state_dim,
            "config": deepcopy(self.cfg), "critic": self.critic.state_dict(),
            "value_norm": self.value_norm.state_dict(), "optimizer": self.optimizer.state_dict(),
        }
        if self.average_mode:
            state.update(average_reward=self.average_reward.clone(), average_value=self.average_value.clone())
        return state

    def load_state_dict(self, state):
        self.cfg = deepcopy(state["config"])
        self.critic.load_state_dict(state["critic"])
        self.value_norm.load_state_dict(state["value_norm"])
        self.value_norm.enabled = self.cfg["value_norm"]
        self.optimizer.load_state_dict(state["optimizer"])
        if self.average_mode:
            self.average_reward.copy_(state["average_reward"])
            self.average_value.copy_(state["average_value"])
