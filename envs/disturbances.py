"""Per-agent 2D forces, projection, and episode wind for ordinary training.

The samplers are stateless; Wind manages the lifetime of their samples.
Callers supply floating point [E, N, 2] forces and a finite nonnegative delta.
"""

import math

import torch


def project_disturbance(disturbance: torch.Tensor, delta: float) -> torch.Tensor:
    """Euclidean projection of each [E, N, 2] vector onto its own L2 ball.

    Scaling before taking the norm avoids overflow for large finite latents.
    Inputs already in the ball (including zero) retain their exact values.
    """
    scale = disturbance.abs().amax(dim=-1, keepdim=True)
    scaled = disturbance / torch.where(scale > 0, scale, 1.0)
    norm = torch.linalg.vector_norm(scaled, dim=-1, keepdim=True)
    limit = delta / norm.clamp_min(1.0)
    return torch.where(scale <= limit, disturbance, scaled * limit)


def zero_disturbance(num_envs: int, n_agents: int, *, device, dtype=torch.float32) -> torch.Tensor:
    return torch.zeros(num_envs, n_agents, 2, device=device, dtype=dtype)


def fixed_wind(num_envs: int, n_agents: int, delta, direction=(1.0, 0.0), *, device, dtype=torch.float32):
    """Force of magnitude delta in one shared direction; caller controls duration."""
    direction = torch.as_tensor(direction, device=device, dtype=dtype)
    unit = direction / torch.linalg.vector_norm(direction)
    return (delta * unit).expand(num_envs, n_agents, 2).clone()


def sample_uniform_circle(num_envs: int, n_agents: int, delta, *, device, dtype=torch.float32, generator=None):
    """Independent uniform directions, each at radius delta."""
    angle = 2 * math.pi * torch.rand(num_envs, n_agents, device=device, dtype=dtype, generator=generator)
    return delta * torch.stack((angle.cos(), angle.sin()), dim=-1)


def sample_uniform_disk(num_envs: int, n_agents: int, delta, *, device, dtype=torch.float32, generator=None):
    """Independent area-uniform disk samples: radius = delta * sqrt(U)."""
    boundary = sample_uniform_circle(num_envs, n_agents, delta, device=device, dtype=dtype, generator=generator)
    radial = torch.rand(num_envs, n_agents, 1, device=boundary.device, dtype=dtype, generator=generator).sqrt()
    return boundary * radial


class Wind:
    """Independent per-agent winds for domain-randomized Simple Spread.

    constant: uniform disk sample held until that environment resets.
    boundary: uniform circle sample held until that environment resets.
    noise: fresh uniform disk samples at every step. none: zero force.
    A dedicated RNG keeps sampling independent of the policy/environment RNGs.
    """

    MODES = ("none", "constant", "boundary", "noise")

    def __init__(self, mode, delta, num_envs, n_agents, *, device, seed=None):
        if mode not in self.MODES:
            raise ValueError(f"wind mode must be one of {self.MODES}, got {mode!r}")
        if not math.isfinite(delta) or delta < 0:
            raise ValueError("wind delta must be finite and nonnegative")
        self.mode, self.delta = mode, float(delta)
        self.num_envs, self.n_agents = num_envs, n_agents
        self.device = torch.device(device)
        self.generator = torch.Generator(device=self.device).manual_seed(0 if seed is None else seed)
        self._force = zero_disturbance(num_envs, n_agents, device=self.device)

    def _sample(self, num_envs):
        sampler = sample_uniform_circle if self.mode == "boundary" else sample_uniform_disk
        return sampler(num_envs, self.n_agents, self.delta, device=self.device, generator=self.generator)

    def redraw(self, env_indices=None):
        """Draw the held wind for new episodes, leaving other environments alone."""
        if self.mode not in ("constant", "boundary") or self.delta == 0:
            return
        if env_indices is None:
            self._force.copy_(self._sample(self.num_envs))
        else:
            self._force[env_indices] = self._sample(env_indices.numel())

    def current(self):
        if self.mode == "noise" and self.delta > 0:
            return self._sample(self.num_envs)
        return self._force
