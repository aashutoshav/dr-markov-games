"""Installed VMAS Simple Spread with an additive force before Holonomic dynamics."""

from vmas.scenarios.mpe.simple_spread import Scenario as SpreadScenario

from envs.disturbances import zero_disturbance


class Scenario(SpreadScenario):
    def make_world(self, batch_dim, device, **kwargs):
        world = super().make_world(batch_dim, device, **kwargs)
        self.pending_disturbance = zero_disturbance(batch_dim, len(world.agents), device=device)
        self._agent_indices = {agent: index for index, agent in enumerate(world.agents)}
        return world

    def reset_world_at(self, env_index=None):
        self.clear_disturbance(env_index)
        super().reset_world_at(env_index)

    def clear_disturbance(self, env_index=None):
        if env_index is None:
            self.pending_disturbance.zero_()
        else:
            self.pending_disturbance[env_index] = 0

    def process_action(self, agent):
        super().process_action(agent)
        # VMAS has already checked/clamped and scaled the team's controls.
        # Holonomic runs immediately after this hook and copies action.u to
        # state.force; writing state.force here would be overwritten.
        agent.action.u = agent.action.u + self.pending_disturbance[:, self._agent_indices[agent]]
