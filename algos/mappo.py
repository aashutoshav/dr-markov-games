import math
from collections import defaultdict
from copy import deepcopy

import torch
import torch.nn.functional as F
from torch import nn

MIN_SCALE = 0.01


def mlp(in_dim: int, hidden: list[int], out_dim: int, out_gain: float) -> nn.Sequential:
    layers, width = [], in_dim
    for size in hidden:
        layers += [nn.Linear(width, size), nn.Tanh()]
        width = size
    layers.append(nn.Linear(width, out_dim))
    for layer in layers:
        if isinstance(layer, nn.Linear):
            nn.init.orthogonal_(layer.weight, gain=math.sqrt(2))
            nn.init.zeros_(layer.bias)
    nn.init.orthogonal_(layers[-1].weight, gain=out_gain)
    return nn.Sequential(*layers)


class Actor(nn.Module):
    def __init__(self, obs_dim: int, n_agents: int, act_dim: int, hidden: list[int]):
        super().__init__()
        self.net = mlp(obs_dim + n_agents, hidden, 2 * act_dim, out_gain=0.01)
        self.scale_bias = math.log(math.expm1(1.0 - MIN_SCALE))  # scale starts at 1

    def forward(self, x: torch.Tensor) -> torch.distributions.Normal:
        loc, raw_scale = self.net(x).chunk(2, dim=-1)
        return torch.distributions.Normal(loc, F.softplus(raw_scale + self.scale_bias) + MIN_SCALE)


class Critic(nn.Module):
    def __init__(self, state_dim: int, hidden: list[int]):
        super().__init__()
        self.net = mlp(state_dim, hidden, 1, out_gain=1.0)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state).squeeze(-1)


class ValueNorm(nn.Module):
    """Debiased running mean and std of value targets, as in the MAPPO paper."""

    def __init__(self, enabled: bool = True, beta: float = 0.99999, eps: float = 1e-5):
        super().__init__()
        self.enabled, self.beta, self.eps = enabled, beta, eps
        self.register_buffer("running_mean", torch.zeros(()))
        self.register_buffer("running_mean_sq", torch.zeros(()))
        self.register_buffer("debias", torch.zeros(()))

    @torch.no_grad()
    def update(self, x: torch.Tensor):
        if not self.enabled:
            return
        self.running_mean.mul_(self.beta).add_((1 - self.beta) * x.mean())
        self.running_mean_sq.mul_(self.beta).add_((1 - self.beta) * x.square().mean())
        self.debias.mul_(self.beta).add_(1 - self.beta)

    def _stats(self):
        debias = self.debias.clamp(min=self.eps)
        mean = self.running_mean / debias
        var = (self.running_mean_sq / debias - mean.square()).clamp(min=1e-2)
        return mean, var.sqrt()

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return x
        mean, std = self._stats()
        return (x - mean) / std

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return x
        mean, std = self._stats()
        return x * std + mean


def gae(rewards, values, dones, last_value, gamma: float, lam: float):
    """Inputs are [T, E]; dones[t] means the episode ended after step t."""
    advantages = torch.zeros_like(rewards)
    running = torch.zeros_like(last_value)
    for t in reversed(range(rewards.shape[0])):
        next_value = last_value if t == rewards.shape[0] - 1 else values[t + 1]
        nonterminal = 1.0 - dones[t].float()
        delta = rewards[t] + gamma * next_value * nonterminal - values[t]
        running = delta + gamma * lam * nonterminal * running
        advantages[t] = running
    return advantages, advantages + values


def fit_critic(critic, optimizer, value_batch, cfg) -> dict[str, float]:
    """Fit detached fixed value targets without constructing or touching an actor."""
    state, target = value_batch["state"].detach(), value_batch["target"].detach()
    losses = []
    for _ in range(cfg["epochs"]):
        for idx in torch.randperm(target.numel(), device=target.device).split(cfg["minibatch_size"]):
            value_loss = (critic(state[idx]) - target[idx]).square().mean()
            optimizer.zero_grad(set_to_none=True)
            value_loss.backward()
            nn.utils.clip_grad_norm_(critic.parameters(), cfg["max_grad_norm"], error_if_nonfinite=True)
            optimizer.step()
            losses.append(value_loss.detach())
    return {"loss/value": torch.stack(losses).mean().item()}


def fit_actor(actor, optimizer, actor_input, actor_batch, cfg) -> dict[str, float]:
    """Clipped-PPO epochs for one actor; obs [n, N, D], u [n, N, A], logp [n, N], adv [n]."""
    obs, u, old_logp, adv = (actor_batch[key] for key in ("obs", "u", "logp", "adv"))
    n = adv.numel()
    clip = cfg["clip_coef"]
    stats = defaultdict(list)
    for _ in range(cfg["epochs"]):
        for idx in torch.randperm(n, device=adv.device).split(cfg["minibatch_size"]):
            dist = actor(actor_input(obs[idx]))
            log_ratio = dist.log_prob(u[idx]).sum(-1) - old_logp[idx]
            ratio = log_ratio.exp()
            team_adv = adv[idx].unsqueeze(-1)
            policy_loss = -torch.min(ratio * team_adv, ratio.clamp(1 - clip, 1 + clip) * team_adv).mean()
            optimizer.zero_grad(set_to_none=True)
            policy_loss.backward()
            nn.utils.clip_grad_norm_(actor.parameters(), cfg["max_grad_norm"])
            optimizer.step()

            with torch.no_grad():
                stats["loss/policy"].append(policy_loss)
                stats["policy/entropy"].append(dist.entropy().sum(-1).mean())
                stats["policy/approx_kl"].append(((ratio - 1) - log_ratio).mean())
                stats["policy/clip_frac"].append(((ratio - 1).abs() > clip).float().mean())
    return {key: torch.stack(values).mean().item() for key, values in stats.items()}


class MAPPO:
    learner_type = "mappo"

    def __init__(self, obs_dim: int, n_agents: int, act_dim: int, u_range: torch.Tensor, cfg: dict, device):
        self.cfg = deepcopy(cfg)
        self.obs_dim = obs_dim
        self.n_agents = n_agents
        self.act_dim = act_dim
        self.u_range = u_range.detach().clone().to(device)
        self.actor = Actor(obs_dim, n_agents, act_dim, cfg["hidden"]).to(device)
        self.critic = Critic(n_agents * obs_dim, cfg["hidden"]).to(device)
        self.value_norm = ValueNorm(cfg["value_norm"]).to(device)
        self.agent_ids = torch.eye(n_agents, device=device)
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=cfg["lr"], eps=cfg["adam_eps"]
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), lr=cfg["lr"], eps=cfg["adam_eps"]
        )

    def actor_input(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.cat([obs, self.agent_ids.expand(*obs.shape[:-1], self.n_agents)], dim=-1)

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.value_norm.denormalize(self.critic(obs.flatten(-2)))

    @torch.no_grad()
    def act(self, obs: torch.Tensor, deterministic: bool = False):
        # PPO works on the pre-tanh sample u; the tanh Jacobian cancels in the ratio.
        dist = self.actor(self.actor_input(obs))
        u = dist.loc if deterministic else dist.sample()
        return u, dist.log_prob(u).sum(-1)

    def env_action(self, u: torch.Tensor) -> torch.Tensor:
        return self.u_range * torch.tanh(u)

    @torch.no_grad()
    def prepare_update(self, batch: dict) -> tuple[dict, dict]:
        """Snapshot one [T, E, ...] rollout; call exactly once per new batch.

        Returns flat actor/value batches. Raw advantages, old log probabilities,
        returns and normalized targets remain fixed through all PPO epochs.
        Only this preparation updates ValueNorm, never either optimizer method.
        """
        n = batch["adv"].numel()
        actor_batch = {
            key: batch[key].detach().reshape(n, *batch[key].shape[2:]).clone()
            for key in ("obs", "u", "logp", "adv")
        }
        returns = batch["returns"].detach().reshape(n).clone()
        self.value_norm.update(returns)
        value_batch = {
            "state": actor_batch["obs"].flatten(-2),
            "returns": returns,
            "target": self.value_norm.normalize(returns),
        }
        return actor_batch, value_batch

    def update_actor(self, actor_batch: dict) -> dict[str, float]:
        """Run configured epochs/minibatches on a prepared actor batch only."""
        return fit_actor(self.actor, self.actor_optimizer, self.actor_input, actor_batch, self.cfg)

    def update_critic(self, value_batch: dict) -> dict[str, float]:
        """Fit fixed prepared targets with the critic's sole optimizer."""
        return fit_critic(self.critic, self.critic_optimizer, value_batch, self.cfg)

    def update(self, batch: dict) -> dict[str, float]:
        """Original training entry point: prepare once, then update each network."""
        actor_batch, value_batch = self.prepare_update(batch)
        actor_stats = self.update_actor(actor_batch)
        return {**actor_stats, **self.update_critic(value_batch)}

    def state_dict(self) -> dict:
        return {
            "learner_type": self.learner_type,
            "config": deepcopy(self.cfg),
            "dimensions": {"obs_dim": self.obs_dim, "n_agents": self.n_agents, "act_dim": self.act_dim},
            "u_range": self.u_range.detach().clone(),
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "value_norm": self.value_norm.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
        }

    def load_state_dict(self, state: dict):
        self.cfg = deepcopy(state["config"])
        self.u_range.copy_(state["u_range"])
        self.actor.load_state_dict(state["actor"])
        self.critic.load_state_dict(state["critic"])
        self.value_norm.load_state_dict(state["value_norm"])
        self.value_norm.enabled = self.cfg["value_norm"]
        self.actor_optimizer.load_state_dict(state["actor_optimizer"])
        self.critic_optimizer.load_state_dict(state["critic_optimizer"])
