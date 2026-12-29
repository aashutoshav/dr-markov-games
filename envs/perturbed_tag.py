"""Installed VMAS Simple Tag with an additive force before Holonomic dynamics.

Same hook as envs/perturbed_spread.py: the force is added to action.u inside
process_action, after VMAS has range-checked the controls and multiplied them by
each agent's u_multiplier (3 for adversaries, 4 for good agents). The force is
therefore in physical force units and is held over all 10 physics substeps.
"""

from vmas.scenarios.mpe.simple_tag import Scenario as TagScenario

from envs.disturbances import zero_disturbance


class Scenario(TagScenario):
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
        agent.action.u = agent.action.u + self.pending_disturbance[:, self._agent_indices[agent]]
