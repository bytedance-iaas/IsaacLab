# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""G1 flat-ground velocity task on the robot of the official SuperMimic port.

Reuses ``G1TrackingEnv`` for everything about the robot (model, actuators, action scale, state
readout, randomized friction / centre of mass / encoder bias) and replaces the task: uniform velocity
commands, standing resets, a fall termination and the state-only reward of :mod:`flat_task`.
"""

from __future__ import annotations

import math
import re

import torch
from flat_cfg import FlatCfg
from flat_task import FlatTask
from il_env import ACTUATOR_GROUPS, ARMATURE, DAMPING_RATIO, EFFORT, NATURAL_FREQ, TRACKED_BODIES, G1TrackingEnv
from supermimic.utils.gencoord_helpers import compute_gencoord_state
from supermimic.vendor.lab_math import matrix_from_quat, quat_from_euler_xyz, sample_uniform


class G1FlatEnv(G1TrackingEnv):
    """Velocity-command task. ``obs["goal"]`` is the command ``[vx, vy, wz]``."""

    def __init__(self, cfg: FlatCfg):
        super().__init__(cfg)
        dev, N, J = self.device, self.num_envs, self.num_actions
        kp, kd, effort = (torch.zeros(J, device=dev) for _ in range(3))
        for regexes, motor, mult in ACTUATOR_GROUPS.values():
            arm = ARMATURE[motor]
            for i, n in enumerate(self.joint_names):
                if any(re.fullmatch(r, n) for r in regexes):
                    kp[i] = arm * NATURAL_FREQ**2 * mult
                    kd[i] = 2.0 * DAMPING_RATIO * arm * NATURAL_FREQ * mult
                    effort[i] = EFFORT[motor] * mult
        # foot link height in the standing pose, from the same forward kinematics the world model uses
        z3 = torch.zeros(1, 3, device=dev)
        quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=dev)
        root = torch.tensor([[0.0, 0.0, cfg.reset_height]], device=dev)
        pos = self.motion.fk(root, quat, self.default_joint_pos[None], z3, z3, torch.zeros(1, J, device=dev))[0][0]
        feet = [TRACKED_BODIES.index(n) for n in ("left_ankle_roll_link", "right_ankle_roll_link")]
        self.task = FlatTask(
            cfg,
            self.joint_names,
            list(TRACKED_BODIES),
            self.soft_joint_pos_limits,
            self.default_joint_pos,
            self.action_scale,
            kp,
            kd,
            effort,
            pos[feet, 2],
            self.step_dt,
        )
        self.command = torch.zeros(N, 3, device=dev)
        self.command_steps_left = torch.zeros(N, dtype=torch.long, device=dev)
        self._joint_vel_prev = torch.zeros(N, J, device=dev)
        c = cfg
        self._cmd_lo = torch.tensor([c.lin_vel_x_range[0], c.lin_vel_y_range[0], c.ang_vel_z_range[0]], device=dev)
        self._cmd_hi = torch.tensor([c.lin_vel_x_range[1], c.lin_vel_y_range[1], c.ang_vel_z_range[1]], device=dev)

    # ------------------------------------------------------------ commands and resets

    def _sample_commands(self, env_ids: torch.Tensor):
        n = len(env_ids)
        cmd = sample_uniform(self._cmd_lo, self._cmd_hi, (n, 3), device=self.device)
        standing = torch.rand(n, device=self.device) < self.cfg_t.standing_frac
        cmd[standing] = 0.0
        self.command[env_ids] = cmd
        self.command_steps_left[env_ids] = math.ceil(self.cfg_t.command_resample_s / self.step_dt)

    def set_commands(self, command: torch.Tensor):
        """Fix the command of every env (evaluation); it is not resampled afterwards."""
        self.command[:] = command
        self.command_steps_left[:] = int(1e9)

    def _resample_command(self, env_ids: torch.Tensor, forced_frames: torch.Tensor | None = None):
        """Reset ``env_ids`` to the standing pose with a random yaw and root velocity, and draw commands."""
        c, n, dev = self.cfg_t, len(env_ids), self.device
        self.time_steps[env_ids] = 0
        root_pos = torch.zeros(n, 3, device=dev)
        root_pos[:, 2] = c.reset_height
        zero = torch.zeros(n, device=dev)
        root_quat = quat_from_euler_xyz(zero, zero, sample_uniform(-math.pi, math.pi, (n,), device=dev))
        vel = sample_uniform(-c.reset_vel_range, c.reset_vel_range, (n, 6), device=dev)
        joint_pos = self.default_joint_pos[None].expand(n, -1).clone()
        joint_vel = torch.zeros_like(joint_pos)
        self._write_state(env_ids, root_pos, root_quat, vel[:, :3], vel[:, 3:], joint_pos, joint_vel)
        self._sample_commands(env_ids)

    def _update_command(self):
        self.command_steps_left -= 1
        expired = (self.command_steps_left <= 0).nonzero(as_tuple=False).squeeze(-1)
        if expired.numel() > 0:
            self._sample_commands(expired)

    # ------------------------------------------------------------ rewards, terminations, observations

    def _rep(self):
        full = self.full_state()
        return full[:, :7], compute_gencoord_state(full)

    def _terminations(self):
        _, rep = self._rep()
        fell = self.task.terminated(rep)
        time_out = self.episode_length_buf >= self.max_episode_length
        self.motion_end_buf = torch.zeros_like(fell)
        self.term_parts = {"fall": fell}
        return fell, time_out

    def _rewards(self):
        aux, rep = self._rep()
        p, q, v, w = self.body_state()
        t = self.task.terms(
            aux,
            rep,
            (p, matrix_from_quat(q), v, w),
            self._joint_vel_prev,
            self.action,
            self.prev_action,
            self.command,
            self.reset_terminated.float(),
        )
        self.reward_terms = t
        return self.step_dt * sum(t.values())

    def _goal_obs(self, full):
        return self.command.clone()

    def step(self, actions: torch.Tensor):
        self._joint_vel_prev = self.obs_buf["full_state"][:, 13 + self.num_actions :].clone()
        return super().step(actions)
