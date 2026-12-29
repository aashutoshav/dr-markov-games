"""VMAS Simple Tag as two teams of [E, N_team, ...] tensors, with bounded wind.

Teams: "adversary" (red predators, listed first by VMAS) and "good" (green prey).
The teams have different observation sizes (18 vs 16 in 2v2), so each team gets
its own tensors and its own learner.

Team rewards (VMAS defaults): adversaries share 10 x (number of touching
adversary-prey pairs C); each prey gets -10 per adversary touching it. Team
reward is the mean over the team's agents, so r_adv = 10C and r_good = -10C/N_good
(2v2: r_adv = -2 r_good, a scaled zero-sum game). info["catches"] reports C.

Disturbances are given as fractions of each agent's own force limit
u_max_i = u_range * u_multiplier_i (3 for adversaries, 4 for prey). Every
agent's normalized force is projected onto the delta-ball, then scaled by
u_max_i, so delta = 0.3 means 0.9 force units on predators and 1.2 on prey.
"""

import torch
import vmas

from envs.disturbances import Wind, project_disturbance, zero_disturbance
from envs.perturbed_tag import Scenario as PerturbedTag

TEAMS = ("adversary", "good")


class TagEnv:
    def __init__(self, num_envs: int, device, seed=None, max_steps=100, *, delta=0.0, wind="none", **kwargs):
        self.env = vmas.make_env(
            PerturbedTag(),
            num_envs=num_envs,
            device=device,
            seed=seed,
            continuous_actions=True,
            max_steps=max_steps,
            terminated_truncated=True,
            **kwargs,
        )
        self.num_envs, self.max_steps = num_envs, max_steps
        agents = self.env.agents
        self.n_agents = len(agents)
        self.team_index = {
            "adversary": [i for i, a in enumerate(agents) if a.adversary],
            "good": [i for i, a in enumerate(agents) if not a.adversary],
        }
        first = {team: idx[0] for team, idx in self.team_index.items()}
        self.n = {team: len(idx) for team, idx in self.team_index.items()}
        self.obs_dim = {team: self.env.observation_space[first[team]].shape[0] for team in TEAMS}
        self.act_dim = self.env.action_space[0].shape[0]
        self.u_range = {
            team: torch.as_tensor(self.env.action_space[first[team]].high, dtype=torch.float32) for team in TEAMS
        }
        # Per-agent force limit in physical units, [N, 1] for broadcasting over [E, N, 2].
        u_max = [float(a.u_range) * float(a.u_multiplier) for a in agents]
        self.device = self.env.device
        self.u_max = torch.tensor(u_max, device=self.device).unsqueeze(-1)
        for team in TEAMS:
            self.u_range[team] = self.u_range[team].to(self.device)
        self._returns = {team: torch.zeros(num_envs, device=self.device) for team in TEAMS}
        self.wind = Wind(wind, delta, num_envs, self.n_agents, device=self.device, seed=seed)

    def _split(self, per_agent):
        return {team: torch.stack([per_agent[i] for i in idx], dim=1) for team, idx in self.team_index.items()}

    def reset(self) -> dict:
        for r in self._returns.values():
            r.zero_()
        self.wind.redraw()
        return self._split(self.env.reset())

    def physical_force(self, disturbance: torch.Tensor, delta: float) -> torch.Tensor:
        """Normalized [E, N, 2] force -> projected physical force."""
        return project_disturbance(disturbance.detach().float(), delta) * self.u_max

    def step(self, actions: dict, disturbance=None, *, delta=None):
        """actions: {team: [E, N_team, 2]} in [-u_range, u_range].

        disturbance: optional normalized [E, N, 2] force (fraction of u_max);
        requires delta. With neither given, the configured wind is used.
        """
        if disturbance is None and delta is None and self.wind.mode != "none":
            disturbance, delta = self.wind.current(), self.wind.delta
        if disturbance is None:
            applied = zero_disturbance(self.num_envs, self.n_agents, device=self.device)
        else:
            if delta is None:
                raise ValueError("delta must be explicitly provided with disturbance")
            applied = self.physical_force(disturbance, delta)

        joint = torch.empty(self.num_envs, self.n_agents, self.act_dim, device=self.device)
        for team, idx in self.team_index.items():
            joint[:, idx] = actions[team]
        self.env.scenario.pending_disturbance.copy_(applied)
        try:
            obs, rewards, terminated, truncated, _ = self.env.step(list(joint.unbind(dim=1)))
        finally:
            self.env.scenario.clear_disturbance()

        obs, rew = self._split(obs), self._split(rewards)
        reward = {team: rew[team].mean(dim=1) for team in TEAMS}
        done = terminated | truncated
        # Adversaries share 10 * (touching pairs) when adversaries_share_rew (default).
        catches = rew["adversary"][:, 0] / 10.0 if self.env.scenario.adversaries_share_rew else None

        info = {"final_obs": obs, "disturbance": applied, "catches": catches, "episode_return": {}}
        for team in TEAMS:
            self._returns[team] += reward[team]
            info["episode_return"][team] = self._returns[team][done]
            self._returns[team] = torch.where(done, 0.0, self._returns[team])

        if done.all():
            obs = self._split(self.env.reset())
        elif done.any():
            for index in done.nonzero().flatten().tolist():
                next_obs = self.env.reset_at(index)
            obs = self._split(next_obs)
        if done.any():
            self.wind.redraw(done.nonzero().flatten())
        return obs, reward, terminated, truncated, info
