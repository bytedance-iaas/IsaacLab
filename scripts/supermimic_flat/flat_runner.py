# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""SuperMimic runner for the flat velocity task.

Subclass of the official runner: the world model, its learner, the replay buffer, the policy learner
and the training loop (``run``) are the official ones. Replaced: the task routing (one velocity task,
no reference motion), the world-model environment, and the return-based start sampling (it bins the
reference-motion timeline, which this task does not have).
"""

from __future__ import annotations

import torch
from flat_wm_env import FlatWorldModelEnv
from supermimic.learners.policy_learner import ActorCriticPolicyLearner, ActorCriticPolicyLearnerCfg, BpttPolicyLearner
from supermimic.models import MultiEncoderAE, build_mlp
from supermimic.replay_buffer import FieldSpec
from supermimic.runners.supermimic_runner import SuperMimicRunner, SuperMimicRunnerCfg, WorldModel
from supermimic.tasks.task_spec import TaskSpec, build_actor_obs_td

VELOCITY_TASK = TaskSpec(name="velocity", goal_dim=3, extract_training_goal=None, raw_goal_dim=3)


def build_flat_actor(cfg: SuperMimicRunnerCfg, wm: WorldModel, device: str) -> MultiEncoderAE:
    """The official actor with a single goal encoder, fed by the 3-dim velocity command."""
    rep = wm.representation
    obs_dim = rep.rep_state_dim if cfg.actor_obs == "rep_state" else rep.proprio_obs_dim(wm.num_actions)
    return MultiEncoderAE(
        obs_dim=obs_dim,
        action_dim=wm.num_actions,
        task_specs=[VELOCITY_TASK],
        slot_mix={"velocity": 1.0},
        latent_dim=cfg.latent_dim,
        hidden_dims=cfg.actor_hidden_dims,
        latent_bc_weight=0.0,
        history_length=cfg.history_length,
    ).to(device)


class FlatRunner(SuperMimicRunner):
    def _buffer_schema(self) -> dict[str, FieldSpec]:
        schema = super()._buffer_schema()
        schema["command"] = FieldSpec(3)
        return schema

    def _init_policy(self) -> None:
        actor = build_flat_actor(self.cfg, self._wm, self.device)
        self._active_task_specs = [VELOCITY_TASK]
        critic_input_dim = self._representation.rep_state_dim + 3 + self._sim_context.output_dim
        critic = build_mlp(critic_input_dim, self.cfg.critic_hidden_dims, output_dim=1).to(self.device)
        self.wm_env = FlatWorldModelEnv(
            dynamics=self._dynamics,
            representation=self._representation,
            task=self.env.unwrapped.task,
            history_length=self.cfg.history_length,
            termination_softness=self.cfg.termination_softness,
        )
        if torch.cuda.is_available():
            self.wm_env.step = torch.compile(self.wm_env.step)
            self.wm_env.reset = torch.compile(self.wm_env.reset)
        self._sampler = None
        policy_cfg = self.cfg.policy
        if isinstance(policy_cfg, ActorCriticPolicyLearnerCfg):
            self.policy_learner = ActorCriticPolicyLearner(actor, critic, self.wm_env, policy_cfg, device=self.device)
        else:
            self.policy_learner = BpttPolicyLearner(actor, self.wm_env, policy_cfg, device=self.device)

    def step(self) -> int:
        with torch.inference_mode():
            obs = self.env.get_observations()
            curr_states = obs["full_state"].to(self.device)
            sim_actor_obs = obs["actor"].to(self.device)
            command = obs["goal"].to(self.device).clone()
            rep_state = self._representation.represent(curr_states)
            aux_state = self._representation.extract_aux_state(curr_states)
            sim_ctx = self._sim_context.read(self.env.unwrapped)
            proprio = self.cfg.actor_obs == "proprio"
            sensor = self._representation.compute_actor_sensor(
                rep_state, sim_ctx, aux_state=aux_state, sim_actor_obs=sim_actor_obs if proprio else None, noisy=proprio
            )
            actor_td = build_actor_obs_td({"velocity": command}, self._collection_history(sensor))
            actions = self.policy_learner.actor(actor_td)
            extra_fields = {"sim_ctx": sim_ctx, "command": command}
            if self._stores_actor_obs:
                extra_fields["actor_obs"] = sim_actor_obs
            next_obs, rewards, dones, extras = self._step_and_store(
                actions, curr_states, actor_td=actor_td, extra_fields=extra_fields
            )
            self._advance_sim_history(next_obs["actor"].to(self.device), dones)
            terminated = self.env.unwrapped.termination_manager.terminated
            self.logger.process_env_step(rewards, terminated, extras)
        self._flush_normalization()
        return self.env.num_envs
