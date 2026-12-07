# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""World-model environment for the flat velocity task.

Same surface as the official ``supermimic.envs.world_model_env.WorldModelEnv`` (``reset`` from a
replay-buffer batch, ``step`` returning observations, reward and a soft termination probability), with
the reference motion removed: the goal is the velocity command stored with the start state, the reward
and the fall rule come from :class:`flat_task.FlatTask`.
"""

from __future__ import annotations

import torch
from flat_task import FlatTask
from supermimic.tasks.task_spec import build_actor_obs_td
from tensordict import TensorDict


class FlatWorldModelEnv:
    def __init__(self, dynamics, representation, task: FlatTask, history_length: int, termination_softness: float):
        if termination_softness <= 0.0:
            raise ValueError(f"termination_softness must be positive, got {termination_softness}")
        self.dynamics = dynamics
        self.representation = representation
        self.task = task
        self.history_length = history_length
        self.max_step_reward = task.max_step_reward
        self._termination_softness = termination_softness

    def reset(self, batch: TensorDict) -> TensorDict:
        """Reset state, command and sensor history to ``batch``."""
        full_states = batch["state"]
        self.aux_state = self.representation.extract_aux_state(full_states).detach()
        self.rep_state = self.representation.represent(full_states).detach()
        self.joint_state = self.representation.joint_state(self.rep_state)
        self.last_actions = batch["prev_action"].detach()
        self.sim_ctx = batch["sim_ctx"]
        self.command = batch["command"]
        if self.history_length > 1:
            self._past_sensors = self._warmstart_past_sensors(batch)
        self._latest_sensor = self._synth_sensor()
        return self.get_observations()

    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor]:
        """Advance one step; the command stays fixed over a rollout."""
        joint_vel_prev = self.joint_state.chunk(2, dim=-1)[1]
        self.aux_state, self.rep_state = self.dynamics(self.rep_state, actions, self.aux_state, self.sim_ctx)
        self.joint_state = self.representation.joint_state(self.rep_state)
        term_prob = self.task.term_prob(self.rep_state, self._termination_softness)
        rewards = self.task.reward(
            self.aux_state,
            self.rep_state,
            self.representation.world_frame_bodies(self.aux_state, self.rep_state),
            joint_vel_prev,
            actions,
            self.last_actions,
            self.command,
            term_prob,
        )
        self.last_actions = actions
        if self.history_length > 1:
            self._past_sensors = torch.cat([self._past_sensors[:, 1:], self._latest_sensor.unsqueeze(1)], dim=1)
        self._latest_sensor = self._synth_sensor()
        return self.get_observations(), rewards, term_prob

    def _synth_sensor(self) -> torch.Tensor:
        return self.representation.compute_actor_sensor(
            self.rep_state,
            self.sim_ctx,
            aux_state=self.aux_state,
            joint_state=self.joint_state,
            last_action=self.last_actions,
            noisy=True,
        )

    def get_observations(self) -> TensorDict:
        history = self._latest_sensor.unsqueeze(1)
        if self.history_length > 1:
            history = torch.cat([self._past_sensors, history], dim=1)
        critic = torch.cat([self.rep_state, self.command, self.sim_ctx], dim=-1)
        return build_actor_obs_td({"velocity": self.command}, history, critic)

    def _warmstart_past_sensors(self, batch: TensorDict) -> torch.Tensor:
        """As the official env: noise the sampled predecessor window, padded slots share one realization."""
        noisy = self.representation.add_proprio_noise(batch["sensor_window"][:, :-1])
        pad = batch["pad_mask"][:, :-1]
        first_real = (~pad).int().argmax(dim=1)
        shared = noisy[torch.arange(len(noisy), device=noisy.device), first_real]
        return torch.where(pad.unsqueeze(-1), shared.unsqueeze(1), noisy)
