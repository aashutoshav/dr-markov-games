import torch

from algos.mappo import MAPPO


def gae(rewards, values, next_values, average_reward: torch.Tensor, lam: float):
    """Average-reward GAE on [T, E] transitions (the process continues across resets)."""
    advantages = torch.zeros_like(rewards)
    running = torch.zeros_like(rewards[0])
    for t in reversed(range(rewards.shape[0])):
        delta = rewards[t] - average_reward + next_values[t] - values[t]
        running = delta + lam * running
        advantages[t] = running
    return advantages, advantages + values


class AVG_MAPPO(MAPPO):
    """MAPPO updates with differential values and the existing APO target shift."""

    learner_type = "avg_reward_mappo"

    def __init__(self, obs_dim: int, n_agents: int, act_dim: int, u_range: torch.Tensor, cfg: dict, device):
        super().__init__(obs_dim, n_agents, act_dim, u_range, cfg, device)
        self.average_reward = torch.zeros((), device=device)
        self.average_value = torch.zeros((), device=device)
        self.average_reward_alpha = cfg["average_reward_alpha"]
        self.value_constraint_nu = cfg["value_constraint_nu"]

    @torch.no_grad()
    def update_average_statistics(self, rewards: torch.Tensor, values: torch.Tensor):
        """Call once per rollout, before differential GAE; reads never update EMA."""
        alpha = self.average_reward_alpha
        self.average_reward.lerp_(rewards.mean(), alpha)
        self.average_value.lerp_(values.mean(), alpha)

    @torch.no_grad()
    def prepare_update(self, batch: dict) -> tuple[dict, dict]:
        actor_batch, value_batch = super().prepare_update(batch)
        # Preserve the existing average value target correction, fixed for this
        # batch. This is not PLAN.md's alternative mean(V)^2 loss penalty.
        shift = self.average_value.clone()
        if self.value_norm.enabled:
            _, value_std = self.value_norm._stats()
            shift = shift / value_std
        value_batch["target"] = value_batch["target"] - self.value_constraint_nu * shift
        return actor_batch, value_batch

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
