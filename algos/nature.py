"""Centralized latent Gaussian PPO adversary; execution projection belongs to the environment."""

import math
from collections import defaultdict
from copy import deepcopy

import torch
import torch.nn.functional as F
from torch import nn

from algos.mappo import MIN_SCALE, mlp


class NatureActor(nn.Module):
    def __init__(self, state_dim: int, n_agents: int, act_dim: int, hidden: list[int]):
        super().__init__()
        self.n_agents, self.act_dim = n_agents, act_dim
        self.net = mlp(state_dim, hidden, 2 * n_agents * act_dim, out_gain=0.01)
        self.scale_bias = math.log(math.expm1(1.0 - MIN_SCALE))

    def forward(self, state: torch.Tensor) -> torch.distributions.Normal:
        loc, raw_scale = self.net(state).chunk(2, dim=-1)
        shape = (*state.shape[:-1], self.n_agents, self.act_dim)
        return torch.distributions.Normal(
            loc.reshape(shape), F.softplus(raw_scale.reshape(shape) + self.scale_bias) + MIN_SCALE
        )


def mean_penalty(mu: torch.Tensor, delta: float) -> torch.Tensor:
    """Only penalize each mean's excess radius, allowing means on the boundary."""
    return (torch.linalg.vector_norm(mu, dim=-1) - delta).relu().square().mean()


class Nature:
    def __init__(self, state_dim: int, n_agents: int, act_dim: int, cfg: dict, device):
        self.cfg = deepcopy(cfg)
        self.cfg.pop("penalty_type", None)  # Discard the obsolete selector from older checkpoints.
        self.dimensions = {"state_dim": state_dim, "n_agents": n_agents, "act_dim": act_dim}
        self.actor = NatureActor(state_dim, n_agents, act_dim, cfg["hidden"]).to(device)
        self.optimizer = torch.optim.Adam(self.actor.parameters(), lr=cfg["lr"], eps=cfg["adam_eps"])

    @torch.no_grad()
    def act(self, state: torch.Tensor, deterministic: bool = False, *, generator=None):
        dist = self.actor(state)
        if deterministic:
            z = dist.loc
        elif generator is None:
            z = dist.sample()
        else:
            noise = torch.randn(dist.loc.shape, device=state.device, dtype=dist.loc.dtype, generator=generator)
            z = dist.loc + dist.scale * noise
        return z, dist.log_prob(z).sum(dim=(-1, -2))

    def update(self, batch: dict) -> dict[str, float]:
        """Update flat latent samples [B,N,A] with scalar advantages/logp [B].

        The caller supplies Nature's advantage, i.e. negative team advantage.
        z and logp must describe the pre-projection Gaussian sample, never the
        executed force. Targets are detached before any optimization. Optional
        disturbance is the force returned by env.step, used only for diagnostics.
        """
        state, z, old_logp, adv = (batch[key].detach() for key in ("state", "z", "logp", "adv"))
        delta = float(batch["delta"])
        if not math.isfinite(delta) or delta < 0:
            raise ValueError("Nature delta must be finite and nonnegative")
        clip, stats = self.cfg["clip_coef"], defaultdict(list)
        for _ in range(self.cfg["epochs"]):
            for idx in torch.randperm(adv.numel(), device=adv.device).split(self.cfg["minibatch_size"]):
                dist = self.actor(state[idx])
                log_ratio = dist.log_prob(z[idx]).sum(dim=(-1, -2)) - old_logp[idx]
                ratio = log_ratio.exp()
                policy_loss = -torch.min(ratio * adv[idx], ratio.clamp(1 - clip, 1 + clip) * adv[idx]).mean()
                radius = dist.loc.norm(dim=-1)
                penalty = mean_penalty(dist.loc, delta)
                entropy = dist.entropy().sum(dim=(-1, -2)).mean()
                loss = policy_loss + self.cfg["mean_penalty_coef"] * penalty - self.cfg["entropy_coef"] * entropy
                if not torch.isfinite(loss).item():
                    raise FloatingPointError("nonfinite Nature loss")
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), self.cfg["max_grad_norm"], error_if_nonfinite=True)
                self.optimizer.step()
                with torch.no_grad():
                    for key, value in {
                        "loss/policy": policy_loss, "loss/penalty": penalty,
                        "loss/mean_penalty": penalty,
                        "policy/penalty_radius": radius.mean(),
                        "policy/penalty_violation_fraction": (radius > delta).float().mean(),
                        "policy/entropy": entropy, "policy/approx_kl": ((ratio - 1) - log_ratio).mean(),
                        "policy/clip_frac": ((ratio - 1).abs() > clip).float().mean(),
                        "policy/std": dist.scale.mean(), "policy/mean_norm": dist.loc.norm(dim=-1).mean(),
                    }.items():
                        stats[key].append(value.detach())
        metrics = {key: torch.stack(values).mean().item() for key, values in stats.items()}
        latent_norm = z.norm(dim=-1)
        metrics["disturbance/latent_norm_mean"] = latent_norm.mean().item()
        metrics["disturbance/latent_norm_max"] = latent_norm.max().item()
        if "disturbance" in batch:
            actual_norm = batch["disturbance"].detach().norm(dim=-1)
            metrics["disturbance/norm_mean"] = actual_norm.mean().item()
            metrics["disturbance/norm_max"] = actual_norm.max().item()
        return metrics

    def state_dict(self) -> dict:
        return {
            "learner_type": "nature",
            "dimensions": dict(self.dimensions),
            "config": deepcopy(self.cfg),
            "actor": self.actor.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }

    def load_state_dict(self, state: dict):
        self.cfg = deepcopy(state["config"])
        self.cfg.pop("penalty_type", None)
        self.actor.load_state_dict(state["actor"])
        self.optimizer.load_state_dict(state["optimizer"])
