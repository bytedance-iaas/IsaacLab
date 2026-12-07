# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Isaac Lab 3.0 replacement of the mjlab layer that official SuperMimic trains on.

Official SuperMimic (HybridRobotics/supermimic) builds its simulator from mjlab's
``SuperMimic-GenCoord-G1`` task: ``unitree_g1_flat_tracking_env_cfg`` + ``gencoord_env_cfg``.
This module rebuilds that task on Isaac Lab 3.0 with a PhysX or Newton (MuJoCo Warp) backend
and exposes the small surface the official runner reads (``RslRlVecEnvWrapper``-like
``step``/``reset``/``get_observations`` plus ``unwrapped`` managers).

Conventions at the boundary (everything the algorithm sees is in mjlab's conventions):
  * quaternions are wxyz (Isaac Lab 3.0 is xyzw);
  * joints are in the MJCF order of mjlab's g1.xml (= LAFAN1 CSV order); the simulator's
    joint order is mapped by name, separately for each backend;
  * positions are relative to each env origin.

Each mjlab piece reproduced here names its source in a comment.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import mujoco
import numpy as np
import torch
import warp as wp
from port_cfg import TrackCfg  # noqa: F401
from supermimic.representations import assemble_anchor_window, motion_anchor_window, motion_goal_window
from supermimic.vendor.forward_kinematics import ForwardKinematics
from supermimic.vendor.lab_math import (
    quat_apply,
    quat_apply_inverse,
    quat_error_magnitude,
    quat_from_euler_xyz,
    quat_inv,
    quat_mul,
    sample_uniform,
    yaw_quat,
)
from supermimic.vendor.motion import MotionLoader

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils import configclass

# ---------------------------------------------------- G1 model (mjlab asset_zoo/robots/unitree_g1/g1_constants.py)


def reflected_inertia_from_two_stage_planetary(rotor_inertia, gear_ratio) -> float:
    """Verbatim from mjlab/utils/actuator.py."""
    assert gear_ratio[0] == 1
    r1 = rotor_inertia[0] * (gear_ratio[1] * gear_ratio[2]) ** 2
    r2 = rotor_inertia[1] * gear_ratio[2] ** 2
    r3 = rotor_inertia[2]
    return r1 + r2 + r3


ARMATURE = {
    "5020": reflected_inertia_from_two_stage_planetary(
        (0.139e-4, 0.017e-4, 0.169e-4), (1, 1 + (46 / 18), 1 + (56 / 16))
    ),
    "7520_14": reflected_inertia_from_two_stage_planetary((0.489e-4, 0.098e-4, 0.533e-4), (1, 4.5, 1 + (48 / 22))),
    "7520_22": reflected_inertia_from_two_stage_planetary((0.489e-4, 0.109e-4, 0.738e-4), (1, 4.5, 5)),
    "4010": reflected_inertia_from_two_stage_planetary((0.068e-4, 0.0, 0.0), (1, 5, 5)),
}
EFFORT = {"5020": 25.0, "7520_14": 88.0, "7520_22": 139.0, "4010": 5.0}
NATURAL_FREQ = 10 * 2.0 * 3.1415926535  # 10Hz
DAMPING_RATIO = 2.0

# (joint regex tuple, motor, multiplier) -- G1_ACTUATOR_* in g1_constants.py
ACTUATOR_GROUPS = {
    "5020": (
        (
            ".*_elbow_joint",
            ".*_shoulder_pitch_joint",
            ".*_shoulder_roll_joint",
            ".*_shoulder_yaw_joint",
            ".*_wrist_roll_joint",
        ),
        "5020",
        1.0,
    ),
    "7520_14": ((".*_hip_pitch_joint", ".*_hip_yaw_joint", "waist_yaw_joint"), "7520_14", 1.0),
    "7520_22": ((".*_hip_roll_joint", ".*_knee_joint"), "7520_22", 1.0),
    "4010": ((".*_wrist_pitch_joint", ".*_wrist_yaw_joint"), "4010", 1.0),
    "waist": (("waist_pitch_joint", "waist_roll_joint"), "5020", 2.0),
    "ankle": ((".*_ankle_pitch_joint", ".*_ankle_roll_joint"), "5020", 2.0),
}

# KNEES_BENT_KEYFRAME
INIT_POS = (0.0, 0.0, 0.76)
INIT_JOINT_POS = {
    ".*_hip_pitch_joint": -0.312,
    ".*_knee_joint": 0.669,
    ".*_ankle_pitch_joint": -0.363,
    ".*_elbow_joint": 0.6,
    "left_shoulder_roll_joint": 0.2,
    "left_shoulder_pitch_joint": 0.2,
    "right_shoulder_roll_joint": -0.2,
    "right_shoulder_pitch_joint": 0.2,
}

# mjlab tasks/tracking/config/g1/env_cfgs.py
TRACKED_BODIES = (
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
)
FOOT_BODIES = ("left_ankle_roll_link", "right_ankle_roll_link")  # carry exactly the foot[1-7] capsules
COM_BODY = "torso_link"


# ---------------------------------------------------------------- small facades the official runner reads


class _Term:
    def __init__(self, weight=None, params=None):
        self.weight, self.params = weight, params or {}


# ---------------------------------------------------------------- environment


class G1TrackingEnv:
    """mjlab ManagerBasedRlEnv(SuperMimic-GenCoord-G1) + RslRlVecEnvWrapper, on Isaac Lab 3.0."""

    def __init__(self, cfg: TrackCfg):
        self.cfg_t = cfg
        self.device = cfg.device
        dev = self.device
        self.decimation = cfg.decimation
        self.physics_dt = cfg.physics_dt
        self.step_dt = cfg.physics_dt * cfg.decimation
        self.max_episode_length = int(1e9) if cfg.play else math.ceil(cfg.episode_length_s / self.step_dt)

        # ---- MuJoCo model of the same MJCF: canonical joint order, limits, FK ----
        mj = mujoco.MjModel.from_xml_path(cfg.g1_xml)
        self.mj_model = mj
        hinge = [j for j in range(mj.njnt) if mj.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
        self.joint_names = [mj.joint(j).name for j in hinge]
        self.body_names_mj = [mj.body(b).name for b in range(1, mj.nbody)]
        J = len(self.joint_names)
        self.num_actions = J

        # ---- simulator ----
        if cfg.physics == "newton":
            _patch_newton_tendon_control()
        self.sim = SimulationContext(self._sim_cfg())
        self.il_scene = InteractiveScene(_scene_cfg(cfg, self))
        self.sim.reset()
        self.robot = self.il_scene["robot"]
        sim_joints = list(self.robot.joint_names)
        sim_bodies = list(self.robot.body_names)
        assert sorted(sim_joints) == sorted(self.joint_names), (sim_joints, self.joint_names)
        # canonical index -> simulator index
        self.j_sim = torch.tensor([sim_joints.index(n) for n in self.joint_names], device=dev)
        self.j_canon = torch.empty_like(self.j_sim)
        self.j_canon[self.j_sim] = torch.arange(J, device=dev)
        self.tracked_sim = torch.tensor([sim_bodies.index(n) for n in TRACKED_BODIES], device=dev)
        self.anchor_sim = sim_bodies.index(cfg.anchor_body)
        assert self.anchor_sim == 0 or sim_bodies[0] == "pelvis"
        self.com_body_sim = sim_bodies.index(COM_BODY)

        # ---- FK on the MJCF (mjlab MotionCommand.__init__) ----
        body_ids = torch.arange(1, mj.nbody)
        joint_q_adr = torch.tensor([int(mj.jnt_qposadr[j]) for j in hinge])
        body_rows = torch.tensor([self.body_names_mj.index(n) for n in TRACKED_BODIES])
        fk = ForwardKinematics(mj, body_ids, joint_q_adr, body_rows, device=dev)
        assert fk.joint_names == self.joint_names
        self.motion = MotionLoader(cfg.motion_files, fk, device=dev)
        self.motion_anchor_body_index = TRACKED_BODIES.index(cfg.anchor_body)
        self._body_state = self.motion.body_state

        # ---- action term (JointPositionAction, use_default_offset, scale = G1_ACTION_SCALE) ----
        d = self.robot.data
        self.default_joint_pos = d.default_joint_pos.torch[0, self.j_sim].clone()
        self.action_scale, self.joint_armature = self._action_scale()
        self.action_offset = self.default_joint_pos.clone()
        # soft limits: from the MJCF ranges and soft_joint_pos_limit_factor=0.9 (mjlab Entity)
        rng = torch.tensor(np.array([mj.jnt_range[j] for j in hinge]), dtype=torch.float32, device=dev)
        mid, half = rng.mean(-1), 0.5 * (rng[:, 1] - rng[:, 0])
        self.soft_joint_pos_limits = torch.stack([mid - 0.9 * half, mid + 0.9 * half], -1)

        N = cfg.num_envs
        self.num_envs = N
        self.env_origins = self.il_scene.env_origins
        self.action = torch.zeros(N, J, device=dev)
        self.prev_action = torch.zeros(N, J, device=dev)
        self.episode_length_buf = torch.zeros(N, dtype=torch.long, device=dev)
        self.time_steps = torch.zeros(N, dtype=torch.long, device=dev)
        self.bin_count = int(self.motion.time_step_total // (0.2 / self.step_dt)) + 1
        self._external_probs = torch.full((self.bin_count,), 1.0 / self.bin_count, device=dev)
        self.body_pos_relative_w = torch.zeros(N, len(TRACKED_BODIES), 3, device=dev)
        self.body_quat_relative_w = torch.zeros(N, len(TRACKED_BODIES), 4, device=dev)
        self.body_quat_relative_w[..., 0] = 1.0
        self.reset_terminated = torch.zeros(N, dtype=torch.bool, device=dev)
        self.reset_time_outs = torch.zeros(N, dtype=torch.bool, device=dev)
        self.motion_end_buf = torch.zeros(N, dtype=torch.bool, device=dev)
        self.extras: dict = {}

        # ---- startup domain randomization (events foot_friction, base_com, encoder_bias) ----
        self.foot_friction = torch.full((N, 1), cfg.nominal_foot_friction, device=dev)
        self.encoder_bias = torch.zeros(N, J, device=dev)
        com_off = torch.zeros(N, 3, device=dev)
        if cfg.randomize:
            self.foot_friction[:] = sample_uniform(*cfg.foot_friction_range, (N, 1), device=dev)
            lo = torch.tensor([r[0] for r in cfg.com_ranges], device=dev)
            hi = torch.tensor([r[1] for r in cfg.com_ranges], device=dev)
            com_off = sample_uniform(lo, hi, (N, 3), device=dev)
            self.encoder_bias = sample_uniform(*cfg.encoder_bias_range, (N, J), device=dev)
        skip = cfg.debug_skip.split(",")
        if "friction" not in skip:
            self._apply_friction()
        if "com" not in skip:
            self._apply_com(com_off)
        else:
            self.com_offset = com_off

        # ---- the attributes the official runner/representation read via env.unwrapped ----
        self.cfg = SimpleNamespace(
            decimation=cfg.decimation,
            rewards={k: _Term(weight=w) for k, (w, _) in cfg.rewards.items()},
            terminations={
                "anchor_pos": _Term(params={"threshold": cfg.anchor_pos_threshold}),
                "anchor_ori": _Term(params={"threshold": cfg.anchor_ori_threshold}),
            },
            events={"foot_friction": None, "base_com": None, "encoder_bias": None},
        )
        robot_facade = SimpleNamespace(
            data=SimpleNamespace(
                default_joint_pos=self.default_joint_pos[None].expand(N, J),
                soft_joint_pos_limits=self.soft_joint_pos_limits[None].expand(N, J, 2),
            ),
            num_joints=J,
        )
        self.scene = {"robot": robot_facade}  # what env.unwrapped.scene means to the official code
        self._motion_term = _MotionTermView(self)
        self.command_manager = SimpleNamespace(get_term=lambda name: self._motion_term)
        self.termination_manager = _TerminationView(self)
        action_term = SimpleNamespace(scale=self.action_scale[None], _offset=self.action_offset[None])
        self.action_manager = _ActionView(self, action_term)
        self.unwrapped = self

    # ------------------------------------------------------------ construction helpers

    def _sim_cfg(self):
        c = self.cfg_t
        if c.physics == "newton":
            from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

            physics = NewtonCfg(
                solver_cfg=MJWarpSolverCfg(
                    njmax=c.njmax,
                    nconmax=c.nconmax,
                    iterations=c.mj_iterations,
                    ls_iterations=c.mj_ls_iterations,
                    solver="newton",
                    integrator="implicitfast",
                    cone="pyramidal",
                    impratio=1.0,
                    ccd_iterations=50,
                    use_mujoco_contacts=True,
                ),
                num_substeps=1,
            )
        else:
            from isaaclab_physx.physics import PhysxCfg

            physics = PhysxCfg(gpu_found_lost_pairs_capacity=2**23, gpu_total_aggregate_pairs_capacity=2**23)
        return sim_utils.SimulationCfg(dt=c.physics_dt, device=c.device, physics=physics)

    def _action_scale(self):
        # G1_ACTION_SCALE = 0.25 * effort_limit / stiffness, per actuator group
        import re

        scale = torch.zeros(self.num_actions, device=self.device)
        for regexes, motor, mult in ACTUATOR_GROUPS.values():
            kp = ARMATURE[motor] * NATURAL_FREQ**2 * mult  # STIFFNESS_* (x2 for waist/ankle)
            effort = EFFORT[motor] * mult
            for i, n in enumerate(self.joint_names):
                if any(re.fullmatch(r, n) for r in regexes):
                    scale[i] = 0.25 * effort / kp
        assert bool((scale > 0).all())
        return scale, None

    def _shape_slices(self):
        """Per simulator body: its slice of the articulation's shapes (backend order)."""
        r = self.robot
        if self.cfg_t.physics == "newton":
            counts = list(r.backend_num_shapes_per_body)
        else:
            counts = []
            for link_path in r.root_view.link_paths[0]:
                counts.append(r._physics_sim_view.create_rigid_body_view(link_path).max_shapes)
        starts = np.concatenate([[0], np.cumsum(counts)])
        backend = r.map_body_ids_to_backend(list(range(len(r.body_names))))
        return {name: slice(int(starts[b]), int(starts[b + 1])) for name, b in zip(r.body_names, backend)}, int(
            starts[-1]
        )

    def _apply_friction(self):
        """Effective foot-ground friction = the env's foot friction; other robot geoms frictionless.

        mjlab: foot geoms condim=3, priority=1, friction shared U(0.3, 1.2) per env; every other robot
        geom condim=1 (frictionless). Isaac Lab has neither condim nor priority, so the same contact law is
        reproduced with per-shape friction and the ground's combine rule (see port notes).
        """
        slices, S = self._shape_slices()
        N, dev = self.num_envs, self.device
        floor = self.cfg_t.newton_min_mu if self.cfg_t.physics == "newton" else 0.0
        mu = torch.full((N, S), floor, device=dev)
        for b in FOOT_BODIES:
            sl = slices[b]
            mu[:, sl] = self.foot_friction
        self.foot_shape_count = sum(slices[b].stop - slices[b].start for b in FOOT_BODIES)
        if self.cfg_t.physics == "newton":
            from isaaclab_newton.physics import NewtonManager
            from newton import ModelFlags

            model = NewtonManager.get_model()
            view = wp.to_torch(self.robot._root_view.get_attribute("shape_material_mu", model)[:, 0])
            view[:] = mu
            # MuJoCo combines a pair by max: ground 0 leaves the robot shape's value
            shape_body = wp.to_torch(model.shape_body)
            mu_all = wp.to_torch(model.shape_material_mu)
            mu_all[shape_body < 0] = floor
            NewtonManager.add_model_change(ModelFlags.SHAPE_PROPERTIES)
        else:
            mats = wp.to_torch(self.robot.root_view.get_material_properties()).clone()
            mats[..., 0] = mu.cpu()
            mats[..., 1] = mu.cpu()
            mats[..., 2] = 0.0
            ids = torch.arange(N, dtype=torch.int32)
            self.robot.root_view.set_material_properties(
                wp.from_torch(mats.contiguous(), dtype=wp.float32), wp.from_torch(ids, dtype=wp.int32)
            )

    def _apply_com(self, offset: torch.Tensor):
        d = self.robot.data
        self.default_com = d.body_com_pose_b.torch[:, self.com_body_sim].clone()
        coms = self.default_com.clone()
        coms[:, :3] += offset
        ids = torch.tensor([self.com_body_sim], dtype=torch.int, device=self.device)
        if self.cfg_t.physics == "newton":
            self.robot.set_coms_index(coms=coms[:, None, :3].contiguous(), body_ids=ids)
        else:
            self.robot.set_coms_index(coms=coms[:, None].contiguous(), body_ids=ids)
        self.com_offset = offset

    # ------------------------------------------------------------ state readout (canonical conventions)

    @staticmethod
    def _wxyz(q):
        return q[..., [3, 0, 1, 2]]

    @staticmethod
    def _xyzw(q):
        return q[..., [1, 2, 3, 0]]

    def root_state(self):
        d = self.robot.data
        pos = d.root_link_pos_w.torch - self.env_origins
        quat = self._wxyz(d.root_link_quat_w.torch)
        return pos, quat, d.root_link_lin_vel_w.torch, d.root_link_ang_vel_w.torch

    def joint_state(self):
        d = self.robot.data
        return d.joint_pos.torch[:, self.j_sim], d.joint_vel.torch[:, self.j_sim]

    def body_state(self):
        """Tracked bodies, world frame without env origins, wxyz (mjlab body_link_*_w)."""
        d = self.robot.data
        p = d.body_link_pos_w.torch[:, self.tracked_sim] - self.env_origins[:, None]
        q = self._wxyz(d.body_link_quat_w.torch[:, self.tracked_sim])
        return p, q, d.body_link_lin_vel_w.torch[:, self.tracked_sim], d.body_link_ang_vel_w.torch[:, self.tracked_sim]

    def full_state(self):
        # gencoord_env_cfg full_state group:
        # root_pos(-origins), root_quat, joint_pos, root_lin_vel, root_ang_vel, joint_vel
        p, q, v, w = self.root_state()
        jp, jv = self.joint_state()
        return torch.cat([p, q, jp, v, w, jv], -1)

    # ------------------------------------------------------------ motion command (mjlab MotionCommand)

    def ref_body_state(self):
        return self._body_state(self.time_steps)

    def set_sampling_distribution(self, probs: torch.Tensor) -> None:
        probs = probs.detach().to(self.device, dtype=torch.float).clamp_min(0.0)
        total = probs.sum()
        if probs.numel() != self.bin_count or not torch.isfinite(total) or total <= 0:
            return
        self._external_probs = probs / total

    def _sample_bins(self, env_ids, probs):
        sampled_bins = torch.multinomial(probs, len(env_ids), replacement=True)
        total = self.motion.time_step_total - 1
        lo = (sampled_bins * total) // self.bin_count
        hi = ((sampled_bins + 1) * total) // self.bin_count
        jitter = sample_uniform(0.0, 1.0, (len(env_ids),), device=self.device)
        self.time_steps[env_ids] = lo + (jitter * (hi - lo)).long()

    def _resample_command(self, env_ids: torch.Tensor, forced_frames: torch.Tensor | None = None):
        c = self.cfg_t
        if forced_frames is not None:
            self.time_steps[env_ids] = forced_frames
        elif c.sampling_mode == "start":
            ends = self.motion.motion_ends
            starts = torch.cat([ends.new_zeros(1), ends[:-1]])
            clips = torch.randint(len(starts), (len(env_ids),), device=self.device)
            self.time_steps[env_ids] = starts[clips]
        elif c.sampling_mode == "uniform":
            self.time_steps[env_ids] = torch.randint(
                0, self.motion.time_step_total - 1, (len(env_ids),), device=self.device
            )
        else:
            assert c.sampling_mode == "external", c.sampling_mode
            self._sample_bins(env_ids, self._external_probs)
        frames = self.time_steps[env_ids]
        on_last = torch.isin(frames, self.motion.motion_ends - 1)
        frames = torch.where(on_last, frames - 1, frames)
        self.time_steps[env_ids] = frames

        bp, bq, bv, bw = self._body_state(frames)
        root_pos, root_ori = bp[:, 0].clone(), bq[:, 0].clone()
        root_lin_vel, root_ang_vel = bv[:, 0].clone(), bw[:, 0].clone()
        n = len(env_ids)
        keys = ["x", "y", "z", "roll", "pitch", "yaw"]
        ranges = torch.tensor([c.pose_range.get(k, (0.0, 0.0)) for k in keys], device=self.device)
        rs = sample_uniform(ranges[:, 0], ranges[:, 1], (n, 6), device=self.device)
        root_pos += rs[:, 0:3]
        root_ori = quat_mul(quat_from_euler_xyz(rs[:, 3], rs[:, 4], rs[:, 5]), root_ori)
        ranges = torch.tensor([c.velocity_range.get(k, (0.0, 0.0)) for k in keys], device=self.device)
        rs = sample_uniform(ranges[:, 0], ranges[:, 1], (n, 6), device=self.device)
        root_lin_vel += rs[:, :3]
        root_ang_vel += rs[:, 3:]
        joint_pos = self.motion.joint_pos[frames].clone()
        joint_vel = self.motion.joint_vel[frames]
        joint_pos += sample_uniform(
            c.joint_position_range[0], c.joint_position_range[1], joint_pos.shape, device=self.device
        )
        lim = self.soft_joint_pos_limits
        joint_pos = torch.clip(joint_pos, lim[:, 0], lim[:, 1])
        self._write_state(env_ids, root_pos, root_ori, root_lin_vel, root_ang_vel, joint_pos, joint_vel)

    def _write_state(self, env_ids, root_pos, root_quat, lin_vel, ang_vel, joint_pos, joint_vel):
        r = self.robot
        ids = env_ids.to(torch.int32)
        pose = torch.cat([root_pos + self.env_origins[env_ids], self._xyzw(root_quat)], -1)
        r.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=ids)
        r.write_root_link_velocity_to_sim_index(root_velocity=torch.cat([lin_vel, ang_vel], -1), env_ids=ids)
        jp = joint_pos[:, self.j_canon]
        jv = joint_vel[:, self.j_canon]
        r.write_joint_position_to_sim_index(position=jp, env_ids=ids)
        r.write_joint_velocity_to_sim_index(velocity=jv, env_ids=ids)
        # what was written, for observations of freshly reset envs (mjlab calls sim.forward() here)
        self._written[env_ids] = torch.cat([root_pos, root_quat, joint_pos, lin_vel, ang_vel, joint_vel], -1)
        self._fresh[env_ids] = True

    def _update_command(self):
        """mjlab MotionCommand._update_command: advance every env one frame, wrap at clip ends."""
        self.time_steps += 1
        wrap = torch.isin(self.time_steps, self.motion.motion_ends).nonzero(as_tuple=False).squeeze(-1)
        if wrap.numel() > 0:
            self._resample_command(wrap)
        self._update_relative_body_poses()

    def _robot_anchor(self):
        """Robot anchor (pelvis = root link) pose; freshly written envs use the written root."""
        p, q, _, _ = self.root_state()
        if self._fresh.any():
            f = self._fresh[:, None]
            p = torch.where(f, self._written[:, 0:3], p)
            q = torch.where(f, self._written[:, 3:7], q)
        return p, q

    def _update_relative_body_poses(self):
        bp, bq, _, _ = self.ref_body_state()
        a = self.motion_anchor_body_index
        anchor_pos, anchor_quat = bp[:, a], bq[:, a]
        rpos, rquat = self._robot_anchor()
        delta_pos = rpos.clone()
        delta_pos[:, 2] = anchor_pos[:, 2]
        yaw = yaw_quat(quat_mul(rquat, quat_inv(anchor_quat)))[:, None].expand(-1, len(TRACKED_BODIES), -1)
        self.body_quat_relative_w = quat_mul(yaw, bq)
        self.body_pos_relative_w = delta_pos[:, None] + quat_apply(yaw, bp - anchor_pos[:, None])
        self.yaw_offset = yaw

    # ------------------------------------------------------------ rewards and terminations (mjlab mdp)

    def _rewards(self):
        bp, bq, bv, bw = self.ref_body_state()
        a = self.motion_anchor_body_index
        p, q, v, w = self.body_state()
        rp, rq = p[:, a], q[:, a]
        c = self.cfg_t.rewards
        t = {}
        t["motion_global_root_pos"] = torch.exp(-((bp[:, a] - rp) ** 2).sum(-1) / c["motion_global_root_pos"][1] ** 2)
        t["motion_global_root_ori"] = torch.exp(
            -(quat_error_magnitude(bq[:, a], rq) ** 2) / c["motion_global_root_ori"][1] ** 2
        )
        t["motion_body_pos"] = torch.exp(
            -((self.body_pos_relative_w - p) ** 2).sum(-1).mean(-1) / c["motion_body_pos"][1] ** 2
        )
        t["motion_body_ori"] = torch.exp(
            -(quat_error_magnitude(self.body_quat_relative_w, q) ** 2).mean(-1) / c["motion_body_ori"][1] ** 2
        )
        t["motion_body_lin_vel"] = torch.exp(
            -((quat_apply(self.yaw_offset, bv) - v) ** 2).sum(-1).mean(-1) / c["motion_body_lin_vel"][1] ** 2
        )
        t["motion_body_ang_vel"] = torch.exp(
            -((quat_apply(self.yaw_offset, bw) - w) ** 2).sum(-1).mean(-1) / c["motion_body_ang_vel"][1] ** 2
        )
        t["action_rate_l2"] = ((self.action - self.prev_action) ** 2).sum(-1)
        jp, _ = self.joint_state()
        lim = self.soft_joint_pos_limits
        t["joint_limit"] = (-(jp - lim[:, 0]).clip(max=0.0) + (jp - lim[:, 1]).clip(min=0.0)).sum(-1)
        rew = sum(c[k][0] * t[k] for k in t) * self.step_dt
        self.reward_terms = t
        return rew

    def _terminations(self):
        bp, bq, _, _ = self.ref_body_state()
        a = self.motion_anchor_body_index
        p, q, _, _ = self.body_state()
        anchor_pos = (bp[:, a, 2] - p[:, a, 2]).abs() > self.cfg_t.anchor_pos_threshold
        g = torch.tensor([0.0, 0.0, -1.0], device=self.device).expand(self.num_envs, 3)
        ori = (quat_apply_inverse(bq[:, a], g)[:, 2] - quat_apply_inverse(q[:, a], g)[:, 2]).abs()
        anchor_ori = ori > self.cfg_t.anchor_ori_threshold
        time_out = self.episode_length_buf >= self.max_episode_length
        motion_end = torch.isin(self.time_steps + 1, self.motion.motion_ends)
        self.motion_end_buf = motion_end
        self.term_parts = {"anchor_pos": anchor_pos, "anchor_ori": anchor_ori}
        return anchor_pos | anchor_ori, time_out | motion_end

    # ------------------------------------------------------------ observations

    def _goal_obs(self, full):
        content = motion_goal_window(self.motion, self.time_steps)
        target_pos, target_quat = motion_anchor_window(self.motion, self.time_steps)
        rel_pos, rel_ori = assemble_anchor_window(full[:, 0:3], full[:, 3:7], target_pos, target_quat)
        return torch.cat([content, rel_pos, rel_ori], -1)

    def _actor_obs(self, full):
        # _sensor_actor_group:
        # projected_gravity, imu ang vel (pelvis frame), joint_pos_rel(biased), joint_vel, last action
        J = self.num_actions
        q = full[:, 3:7]
        g = torch.tensor([0.0, 0.0, -1.0], device=self.device).expand(self.num_envs, 3)
        jp, w, jv = full[:, 7 : 7 + J], full[:, 7 + J + 3 : 7 + J + 6], full[:, 13 + J :]
        return torch.cat(
            [
                quat_apply_inverse(q, g),
                quat_apply_inverse(q, w),
                jp + self.encoder_bias - self.default_joint_pos,
                jv,
                self.action,
            ],
            -1,
        )

    def _observations(self):
        full = self.full_state()
        if self._fresh.any():
            full = torch.where(self._fresh[:, None], self._written, full)
        return {"full_state": full, "goal": self._goal_obs(full), "actor": self._actor_obs(full)}

    # ------------------------------------------------------------ RslRlVecEnvWrapper surface

    def _reset_idx(self, env_ids, forced_frames=None):
        self._resample_command(env_ids, forced_frames)
        self.action[env_ids] = 0.0
        self.prev_action[env_ids] = 0.0
        self.episode_length_buf[env_ids] = 0
        self.robot.reset(env_ids.to(torch.int32))

    def reset(self, forced_frames: torch.Tensor | None = None):
        if not hasattr(self, "_written"):
            self._written = torch.zeros(self.num_envs, 13 + 2 * self.num_actions, device=self.device)
            self._fresh = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        ids = torch.arange(self.num_envs, device=self.device)
        self._reset_idx(ids, forced_frames)
        self.il_scene.write_data_to_sim()
        self._update_command()
        self.obs_buf = self._observations()
        return self.obs_buf, {}

    def get_observations(self):
        return self.obs_buf

    def step(self, actions: torch.Tensor):
        self.prev_action[:] = self.action
        self.action[:] = actions
        processed = actions * self.action_scale + self.action_offset
        target = processed - self.encoder_bias  # JointPositionAction.apply_actions
        target_sim = target[:, self.j_canon]
        for _ in range(self.decimation):
            self.robot.set_joint_position_target_index(target=target_sim)
            self.il_scene.write_data_to_sim()
            self.sim.step(render=False)
            self.il_scene.update(dt=self.physics_dt)
        self._fresh[:] = False
        self.episode_length_buf += 1
        terminated, time_outs = self._terminations()
        self.reset_terminated, self.reset_time_outs = terminated, time_outs
        rew = self._rewards()
        dones = terminated | time_outs
        reset_ids = dones.nonzero(as_tuple=False).squeeze(-1)
        if reset_ids.numel() > 0:
            self._reset_idx(reset_ids)
            self.il_scene.write_data_to_sim()
        self._update_command()
        self.obs_buf = self._observations()
        extras = {"time_outs": time_outs, "log": {}}
        return self.obs_buf, rew, dones.float(), extras

    def close(self):
        pass


class _MotionTermView:
    def __init__(self, env: G1TrackingEnv):
        self._env = env
        self.cfg = SimpleNamespace(sampling_mode=env.cfg_t.sampling_mode)
        self.motion_anchor_body_index = env.motion_anchor_body_index

    @property
    def motion(self):
        return self._env.motion

    @property
    def time_steps(self):
        return self._env.time_steps

    @property
    def bin_count(self):
        return self._env.bin_count

    def set_sampling_distribution(self, probs):
        self._env.set_sampling_distribution(probs)


class _TerminationView:
    def __init__(self, env):
        self._env = env

    @property
    def terminated(self):
        return self._env.reset_terminated

    @property
    def time_outs(self):
        return self._env.reset_time_outs

    def get_term(self, name):
        assert name == "motion_end"
        return self._env.motion_end_buf


class _ActionView:
    def __init__(self, env, term):
        self._env, self._term = env, term
        self.active_terms = ["joint_pos"]

    @property
    def action(self):
        return self._env.action

    def get_term(self, name):
        return self._term


def _scene_cfg(cfg: TrackCfg, env: G1TrackingEnv) -> InteractiveSceneCfg:

    acts = {}
    for name, (regexes, motor, mult) in ACTUATOR_GROUPS.items():
        arm = ARMATURE[motor]
        acts[name] = ImplicitActuatorCfg(
            joint_names_expr=list(regexes),
            stiffness=arm * NATURAL_FREQ**2 * mult,
            damping=2.0 * DAMPING_RATIO * arm * NATURAL_FREQ * mult,
            armature=arm * mult,
            effort_limit_sim=EFFORT[motor] * mult,
        )
    variant = "mujoco" if cfg.physics == "newton" else "physx"
    robot = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=cfg.g1_usd,
            variants={"Physics": variant},
            activate_contact_sensors=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False, linear_damping=0.0, angular_damping=0.0, max_depenetration_velocity=1.0
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=True, solver_position_iteration_count=8, solver_velocity_iteration_count=4
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(pos=INIT_POS, joint_pos=INIT_JOINT_POS, joint_vel={".*": 0.0}),
        soft_joint_pos_limit_factor=0.9,
        actuators=acts,
    )
    ground_mat = sim_utils.RigidBodyMaterialCfg(
        static_friction=1.0,
        dynamic_friction=1.0,
        restitution=0.0,
        friction_combine_mode="multiply",
        restitution_combine_mode="multiply",
    )

    @configclass
    class _SceneCfg(InteractiveSceneCfg):
        ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg(physics_material=ground_mat))
        robot: ArticulationCfg = None

    s = _SceneCfg(num_envs=cfg.num_envs, env_spacing=4.0, replicate_physics=True)
    s.robot = robot
    return s


_PATCHED: set = set()


def _patch_newton_tendon_control():
    """Work around an Isaac Lab 3.0 Newton bug for MJCF fixed tendons without actuators.

    g1.xml has 8 fixed tendons (limit-only ankle pitch/roll couplings, no actuator on them). Isaac Lab's
    MjWarpTendonControl.create() reads ``model.mujoco.actuator_world``, which does not exist when the
    model has no MuJoCo actuators, and raises. Its contract is to return None when no actuator drives a
    tendon, which is the case here, so do exactly that; the tendon limits stay in the MuJoCo Warp model.
    """
    import importlib

    art_mod = importlib.import_module("isaaclab_newton.assets.articulation.articulation")
    cls_ = art_mod.Articulation
    if "_process_tendons" in _PATCHED:
        return
    orig = cls_._process_tendons

    def _process_tendons(self):
        try:
            orig(self)
        except AttributeError as e:
            if "actuator_world" not in str(e):
                raise
            self._fixed_tendon_control = None
            print("[port] fixed tendons without actuators: tendon control skipped, limits kept", flush=True)

    cls_._process_tendons = _process_tendons
    _PATCHED.add("_process_tendons")
    print(f"[port] patched {cls_.__module__}.{cls_.__name__}._process_tendons", flush=True)
