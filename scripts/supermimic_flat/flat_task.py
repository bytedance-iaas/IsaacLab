# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Velocity-command reward and fall rule of the G1 flat task, computed from the robot state alone.

SuperMimic optimizes the policy through world-model rollouts, so every reward term has to be a
differentiable function of the predicted state and the action. The same functions score the real
simulator step and the imagined step.

Two reward sets:
  * ``isaaclab``: Isaac Lab's ``G1FlatEnvCfg`` terms and weights. The two terms that read the foot
    contact sensor are replaced by state-only versions (foot height decides contact); joint torque is
    recomputed from the PD law.
  * ``paper``: SuperMimic Table A.6 (velocity tracking, action smoothness, joint limits, torso lean and
    torso roll/pitch rate), no guiding terms.
"""

from __future__ import annotations

import re

import torch
from supermimic.utils.gencoord_helpers import decompose_rep_state
from supermimic.vendor.lab_math import quat_apply, quat_apply_inverse, yaw_quat


def _ids(names: list[str], patterns: tuple[str, ...], device) -> torch.Tensor:
    ids = [i for i, n in enumerate(names) if any(re.fullmatch(p, n) for p in patterns)]
    return torch.tensor(ids, dtype=torch.long, device=device)


# joint groups of the reward terms, as regular expressions on joint names (29-DoF G1 of the official port)
JOINT_GROUPS = {
    "leg": (".*_hip_.*", ".*_knee_joint"),
    "ankle": (".*_ankle_pitch_joint", ".*_ankle_roll_joint"),
    "hip": (".*_hip_yaw_joint", ".*_hip_roll_joint"),
    "arm": (".*_shoulder_.*", ".*_elbow_joint", ".*_wrist_.*"),
    "waist": ("waist_.*",),
    "finger": (),
}


class FlatTask:
    """Reward, fall rule and measured velocity of the flat velocity task.

    Args:
        cfg: The task settings (``FlatCfg``).
        joint_names: Joint names in the canonical (MJCF) order of the state.
        body_names: Names of the bodies the forward kinematics returns, in order.
        soft_joint_pos_limits: Soft joint limits [rad], shape [J, 2].
        default_joint_pos: Default joint positions [rad], shape [J].
        action_scale: Action scale [rad], shape [J].
        stiffness: PD stiffness [N*m/rad], shape [J].
        damping: PD damping [N*m*s/rad], shape [J].
        effort_limit: Joint torque limit [N*m], shape [J].
        foot_rest_height: Foot link height when standing [m], shape [2].
        dt: Control period [s].
        joint_groups: Joint-name patterns per reward group; defaults to :data:`JOINT_GROUPS`.
    """

    def __init__(
        self,
        cfg,
        joint_names,
        body_names,
        soft_joint_pos_limits,
        default_joint_pos,
        action_scale,
        stiffness,
        damping,
        effort_limit,
        foot_rest_height,
        dt: float,
        joint_groups: dict | None = None,
    ):
        dev = default_joint_pos.device
        self.cfg, self.dt = cfg, dt
        self.set = cfg.reward_set
        assert self.set in ("isaaclab", "paper"), self.set
        self.mult = dict(cfg.reward_mult)
        self.lim, self.q0 = soft_joint_pos_limits, default_joint_pos
        self.scale, self.kp, self.kd, self.effort = action_scale, stiffness, damping, effort_limit
        self.foot_rest = foot_rest_height
        self.torso = body_names.index("torso_link")
        self.feet = [body_names.index("left_ankle_roll_link"), body_names.index("right_ankle_roll_link")]
        g = {**JOINT_GROUPS, **(joint_groups or {})}
        self.j_leg, self.j_ankle, self.j_hip = (_ids(joint_names, g[k], dev) for k in ("leg", "ankle", "hip"))
        self.j_arm, self.j_waist, self.j_finger = (_ids(joint_names, g[k], dev) for k in ("arm", "waist", "finger"))
        assert all(len(j) > 0 for j in (self.j_leg, self.j_ankle, self.j_hip, self.j_arm, self.j_waist))
        # per-step ceiling of the positive terms, for the critic's value clamp
        positive = {"isaaclab": 1.0 + 1.0 + 0.3, "paper": 2.0 + 2.0}[self.set]
        self.max_step_reward = dt * positive

    # ------------------------------------------------------------ fall rule

    def fall_error(self, rep_state: torch.Tensor) -> torch.Tensor:
        """Normalized fall error; above 1 is a fall (root too low or tilted too far)."""
        z, g_b = rep_state[..., 0], rep_state[..., 3]
        c = self.cfg
        low = (c.reset_height - z) / (c.reset_height - c.fall_height)
        tilt = (1.0 + g_b) / c.fall_tilt
        return torch.maximum(low, tilt)

    def terminated(self, rep_state: torch.Tensor) -> torch.Tensor:
        return self.fall_error(rep_state) > 1.0

    def term_prob(self, rep_state: torch.Tensor, softness: float) -> torch.Tensor:
        """Soft version of :meth:`terminated`, as the official world-model env softens its thresholds."""
        return torch.sigmoid((self.fall_error(rep_state) - 1.0) / softness)

    # ------------------------------------------------------------ reward

    @staticmethod
    def measured(aux_state: torch.Tensor, rep_state: torch.Tensor) -> torch.Tensor:
        """``[vx, vy]`` of the root in its yaw frame [m/s] and the world yaw rate [rad/s], shape [..., 3]."""
        _, _, v_b, w_b, _, _ = decompose_rep_state(rep_state)
        q = aux_state[..., 3:7]
        v_yaw = quat_apply_inverse(yaw_quat(q), quat_apply(q, v_b))
        return torch.cat([v_yaw[..., :2], quat_apply(q, w_b)[..., 2:3]], -1)

    def terms(self, aux_state, rep_state, bodies, joint_vel_prev, action, last_action, command, fall) -> dict:
        """Unweighted-by-dt reward terms of one step.

        Args:
            aux_state: Root pose after the step, shape [B, 7].
            rep_state: Representation state after the step, shape [B, 10 + 2J].
            bodies: World-frame ``(pos, rot_mat, lin_vel, ang_vel)`` of the tracked bodies after the step.
            joint_vel_prev: Joint velocities before the step [rad/s], shape [B, J].
            action: Raw policy output of this step, shape [B, J].
            last_action: Raw policy output of the previous step, shape [B, J].
            command: ``[vx, vy, wz]`` command, shape [B, 3].
            fall: Fall indicator or probability in [0, 1], shape [B].
        """
        _, g_b, v_b, w_b, q, qd = decompose_rep_state(rep_state)
        pos, rot, lin_vel, ang_vel = bodies
        m = self.measured(aux_state, rep_state)
        lin_err = ((m[..., :2] - command[..., :2]) ** 2).sum(-1)
        yaw_err = (m[..., 2] - command[..., 2]) ** 2
        rate = ((action - last_action) ** 2).sum(-1)
        lo, hi = self.lim[:, 0], self.lim[:, 1]
        over = (lo - q).clamp(min=0) + (q - hi).clamp(min=0)
        if self.set == "paper":
            yq = yaw_quat(aux_state[..., 3:7])
            lean = quat_apply_inverse(yq, rot[..., self.torso, :, 2])[..., 1]  # sideways part of the torso up axis
            wt = quat_apply_inverse(yq, ang_vel[..., self.torso, :])
            t = dict(
                lin=2.0 * torch.exp(-lin_err / 0.5**2),
                yaw=2.0 * torch.exp(-yaw_err / 0.5),
                action_rate=-0.3 * rate,
                joint_limit=-2.0 * over.sum(-1),
                lean=-4.0 * lean**2,
                torso_rate=-0.05 * (wt[..., 0] ** 2 + wt[..., 1] ** 2),
            )
        else:
            fz = pos[..., self.feet, 2]
            down = torch.sigmoid((self.foot_rest + 0.015 - fz) / 0.005)  # 1 when a foot is on the ground
            foot_speed = torch.sqrt((lin_vel[..., self.feet, :2] ** 2).sum(-1) + 1e-6)
            moving = (command[..., :2].norm(dim=-1) > 0.1).float()
            acc = (qd - joint_vel_prev) / self.dt
            torque = self.kp * (action * self.scale + self.q0 - q) - self.kd * qd
            torque = torch.maximum(torch.minimum(torque, self.effort), -self.effort)
            dev = (q - self.q0).abs()
            t = dict(
                lin=1.0 * torch.exp(-lin_err / 0.5**2),
                yaw=1.0 * torch.exp(-yaw_err / 0.5**2),
                lin_vel_z=-0.2 * v_b[..., 2] ** 2,
                ang_vel_xy=-0.05 * (w_b[..., :2] ** 2).sum(-1),
                flat_orientation=-1.0 * (g_b[..., :2] ** 2).sum(-1),
                action_rate=-0.005 * rate,
                dof_acc=-1.0e-7 * (acc[..., self.j_leg] ** 2).sum(-1),
                dof_torques=-2.0e-6 * (torque[..., self.j_leg] ** 2).sum(-1),
                # stock: 0.75 * single-stance air time capped at 0.4 s; here one foot lifted, capped at 8 cm
                feet_air=0.3 * ((fz[..., 0] - fz[..., 1]).abs() / 0.08).clamp(max=1.0) * moving,
                feet_slide=-0.1 * (foot_speed * down).sum(-1),
                dof_pos_limits=-1.0 * over[..., self.j_ankle].sum(-1),
                joint_deviation_hip=-0.1 * dev[..., self.j_hip].sum(-1),
                joint_deviation_arms=-0.1 * dev[..., self.j_arm].sum(-1),
                joint_deviation_torso=-0.1 * dev[..., self.j_waist].sum(-1),
                joint_deviation_fingers=-0.05 * dev[..., self.j_finger].sum(-1),
                termination=-self.cfg.termination_penalty * fall,
            )
        for name, k in self.mult.items():
            t[name] = t[name] * k
        return t

    def reward(self, aux_state, rep_state, bodies, joint_vel_prev, action, last_action, command, fall):
        """Per-env reward of one step (terms summed and scaled by the control period)."""
        t = self.terms(aux_state, rep_state, bodies, joint_vel_prev, action, last_action, command, fall)
        return self.dt * sum(t.values())
