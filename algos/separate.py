from copy import deepcopy

import torch
from torch import nn

from algos.mappo import Actor, Critic, ValueNorm, fit_actor, fit_critic


class Critics(nn.Module):
    """One critic per agent on the team state; outputs [..., N]."""

    def __init__(self, state_dim: int, n_agents: int, hidden: list[int]):
        super().__init__()
        self.critics = nn.ModuleList(Critic(state_dim, hidden) for _ in range(n_agents))

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return torch.stack([critic(state) for critic in self.critics], dim=-1)


class ValueNorms(nn.Module):
    """One ValueNorm per agent, applied along the last axis."""

    def __init__(self, n_agents: int, enabled: bool):
        super().__init__()
        self.norms = nn.ModuleList(ValueNorm(enabled) for _ in range(n_agents))

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return torch.stack([norm.normalize(x[..., i]) for i, norm in enumerate(self.norms)], dim=-1)

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        return torch.stack([norm.denormalize(x[..., i]) for i, norm in enumerate(self.norms)], dim=-1)


def own_obs(obs: torch.Tensor) -> torch.Tensor:
    return obs


class SeparateMAPPO:
    """Every agent has its own actor (own observation) and critic (team observations)."""

    learner_type = "separate_mappo"

    def __init__(self, obs_dim: int, n_agents: int, act_dim: int, u_range: torch.Tensor, cfg: dict, device):
        self.cfg = deepcopy(cfg)
        self.obs_dim, self.n_agents, self.act_dim = obs_dim, n_agents, act_dim
        self.u_range = u_range.detach().clone().to(device)
        self.actors = nn.ModuleList(Actor(obs_dim, 0, act_dim, cfg["hidden"]) for _ in range(n_agents)).to(device)
        self.critic = Critics(n_agents * obs_dim, n_agents, cfg["hidden"]).to(device)
        self.value_norm = ValueNorms(n_agents, cfg["value_norm"]).to(device)
        self.actor_optimizers = [torch.optim.Adam(a.parameters(), lr=cfg["lr"], eps=cfg["adam_eps"]) for a in self.actors]
        self.critic_optimizers = [
            torch.optim.Adam(c.parameters(), lr=cfg["lr"], eps=cfg["adam_eps"]) for c in self.critic.critics
        ]

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.value_norm.denormalize(self.critic(obs.flatten(-2)))

    @torch.no_grad()
    def act(self, obs: torch.Tensor, deterministic: bool = False):
        us, logps = [], []
        for i, actor in enumerate(self.actors):
            dist = actor(obs[..., i, :])
            u = dist.loc if deterministic else dist.sample()
            us.append(u)
            logps.append(dist.log_prob(u).sum(-1))
        return torch.stack(us, dim=-2), torch.stack(logps, dim=-1)

    def env_action(self, u: torch.Tensor) -> torch.Tensor:
        return self.u_range * torch.tanh(u)

    def critic_target(self, i: int, returns: torch.Tensor) -> torch.Tensor:
        return self.value_norm.norms[i].normalize(returns)

    def update(self, batch: dict) -> dict[str, float]:
        """batch holds [T, E, N, ...] tensors; adv and returns are [T, E, N]."""
        n = batch["adv"].shape[0] * batch["adv"].shape[1]
        state = batch["obs"].detach().reshape(n, -1)
        per_agent = []
        for i in range(self.n_agents):
            actor_batch = {
                "obs": batch["obs"][:, :, i:i + 1].detach().reshape(n, 1, -1),
                "u": batch["u"][:, :, i:i + 1].detach().reshape(n, 1, -1),
                "logp": batch["logp"][:, :, i:i + 1].detach().reshape(n, 1),
                "adv": batch["adv"][..., i].detach().reshape(n),
            }
            returns = batch["returns"][..., i].detach().reshape(n)
            with torch.no_grad():
                self.value_norm.norms[i].update(returns)
                target = self.critic_target(i, returns)
            stats = fit_actor(self.actors[i], self.actor_optimizers[i], own_obs, actor_batch, self.cfg)
            stats.update(fit_critic(self.critic.critics[i], self.critic_optimizers[i],
                                    {"state": state, "returns": returns, "target": target}, self.cfg))
            per_agent.append(stats)
        team = {key: sum(s[key] for s in per_agent) / self.n_agents for key in per_agent[0]}
        return {**team, **{f"agent{i}/{key}": value for i, s in enumerate(per_agent) for key, value in s.items()}}

    def state_dict(self) -> dict:
        return {
            "learner_type": self.learner_type,
            "config": deepcopy(self.cfg),
            "dimensions": {"obs_dim": self.obs_dim, "n_agents": self.n_agents, "act_dim": self.act_dim},
            "u_range": self.u_range.detach().clone(),
            "actors": self.actors.state_dict(),
            "critics": self.critic.state_dict(),
            "value_norms": self.value_norm.state_dict(),
            "actor_optimizers": [opt.state_dict() for opt in self.actor_optimizers],
            "critic_optimizers": [opt.state_dict() for opt in self.critic_optimizers],
        }

    def load_state_dict(self, state: dict):
        self.cfg = deepcopy(state["config"])
        self.u_range.copy_(state["u_range"])
        self.actors.load_state_dict(state["actors"])
        self.critic.load_state_dict(state["critics"])
        self.value_norm.load_state_dict(state["value_norms"])
        for norm in self.value_norm.norms:
            norm.enabled = self.cfg["value_norm"]
        for opt, opt_state in zip(self.actor_optimizers, state["actor_optimizers"]):
            opt.load_state_dict(opt_state)
        for opt, opt_state in zip(self.critic_optimizers, state["critic_optimizers"]):
            opt.load_state_dict(opt_state)


class SeparateAvgRewardMAPPO(SeparateMAPPO):
    """Per-agent differential critics, each with its own gain and APO value constraint."""

    learner_type = "separate_avg_reward_mappo"

    def __init__(self, obs_dim: int, n_agents: int, act_dim: int, u_range: torch.Tensor, cfg: dict, device):
        super().__init__(obs_dim, n_agents, act_dim, u_range, cfg, device)
        self.average_reward = torch.zeros(n_agents, device=device)
        self.average_value = torch.zeros(n_agents, device=device)
        self.average_reward_alpha = cfg["average_reward_alpha"]
        self.value_constraint_nu = cfg["value_constraint_nu"]

    @torch.no_grad()
    def update_average_statistics(self, rewards: torch.Tensor, values: torch.Tensor):
        """rewards and values are [T, E, N]; call once per rollout, before differential GAE."""
        self.average_reward.lerp_(rewards.mean(dim=(0, 1)), self.average_reward_alpha)
        self.average_value.lerp_(values.mean(dim=(0, 1)), self.average_reward_alpha)

    def critic_target(self, i: int, returns: torch.Tensor) -> torch.Tensor:
        norm = self.value_norm.norms[i]
        shift = self.average_value[i]
        if norm.enabled:
            shift = shift / norm._stats()[1]
        return norm.normalize(returns) - self.value_constraint_nu * shift

    def state_dict(self) -> dict:
        return {
            **super().state_dict(),
            "average_reward": self.average_reward.clone(),
            "average_value": self.average_value.clone(),
        }

    def load_state_dict(self, state: dict):
        super().load_state_dict(state)
        self.average_reward.copy_(state["average_reward"])
        self.average_value.copy_(state["average_value"])
        self.average_reward_alpha = self.cfg["average_reward_alpha"]
        self.value_constraint_nu = self.cfg["value_constraint_nu"]
