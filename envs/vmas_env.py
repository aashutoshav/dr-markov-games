import torch
import vmas

from envs.disturbances import Wind, project_disturbance, zero_disturbance
from envs.perturbed_spread import Scenario as PerturbedSpread


class VmasEnv:
    """VMAS scenario as [E, N, ...] tensors, with a team reward and per-env auto-reset."""

    def __init__(
        self, scenario: str, num_envs: int, device, seed=None, max_steps=None, *,
        delta=0.0, wind="none", **kwargs,
    ):
        self._supports_disturbance = scenario in (
            "simple_spread", "simple_spread.py", "mpe/simple_spread", "mpe/simple_spread.py"
        )
        self.env = vmas.make_env(
            PerturbedSpread() if self._supports_disturbance else scenario,
            num_envs=num_envs,
            device=device,
            seed=seed,
            continuous_actions=True,
            max_steps=max_steps,
            terminated_truncated=True,
            **kwargs,
        )
        self.num_envs = num_envs
        self.max_steps = max_steps
        self.device = torch.device(device)
        self.n_agents = self.env.n_agents
        self.obs_dim = self.env.observation_space[0].shape[0]
        self.act_dim = self.env.action_space[0].shape[0]
        self.u_range = torch.as_tensor(self.env.action_space[0].high, dtype=torch.float32, device=self.device)
        self.device = self.u_range.device
        self._episode_return = torch.zeros(num_envs, device=self.device)
        if wind != "none" and not self._supports_disturbance:
            raise NotImplementedError("ordinary wind is only supported for Simple Spread")
        self.wind = Wind(wind, delta, num_envs, self.n_agents, device=self.device, seed=seed)

    def reset(self) -> torch.Tensor:
        self._episode_return.zero_()
        self.wind.redraw()
        return torch.stack(self.env.reset(), dim=1)

    def step(self, actions: torch.Tensor, disturbance=None, *, delta=None):
        """Step with optional per-agent external forces in physical force units.

        Forces are projected separately for each agent, after control scaling.
        info['disturbance'] retains the executed force even on auto-reset steps.
        Inputs are [E, N, 2] tensors on the environment device; delta is nonnegative.
        With neither disturbance nor delta supplied, use the configured wind.
        Explicit delta with no disturbance selects zero force (e.g. evaluation).
        """
        if disturbance is None and delta is None and self.wind.mode != "none":
            disturbance, delta = self.wind.current(), self.wind.delta
        if disturbance is not None and not self._supports_disturbance:
            raise NotImplementedError("external disturbances are only supported for Simple Spread")
        if disturbance is None:
            applied = zero_disturbance(self.num_envs, self.n_agents, device=self.device)
        else:
            if delta is None:
                raise ValueError("delta must be explicitly provided with disturbance")
            # Project in VMAS's execution dtype so diagnostics match the applied force.
            applied = project_disturbance(disturbance.detach().float(), delta)

        if self._supports_disturbance:
            self.env.scenario.pending_disturbance.copy_(applied)
        try:
            obs, rewards, terminated, truncated, _ = self.env.step(list(actions.unbind(dim=1)))
        finally:
            if self._supports_disturbance:
                self.env.scenario.clear_disturbance()
        obs = torch.stack(obs, dim=1)
        reward = torch.stack(rewards, dim=1).mean(dim=1)
        done = terminated | truncated

        self._episode_return += reward
        info = {"final_obs": obs, "episode_return": self._episode_return[done], "disturbance": applied}
        self._episode_return = torch.where(done, 0.0, self._episode_return)

        if done.all():
            obs = torch.stack(self.env.reset(), dim=1)
        elif done.any():
            for index in done.nonzero().flatten().tolist():
                next_obs = self.env.reset_at(index)
            obs = torch.stack(next_obs, dim=1)
        if done.any():
            self.wind.redraw(done.nonzero().flatten())
        return obs, reward, terminated, truncated, info
