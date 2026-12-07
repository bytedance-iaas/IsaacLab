# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Run SuperMimic on Isaac Lab's stock ``Isaac-Velocity-Flat-G1`` task (Newton backend).

The simulator side is the stock task, untouched: its 37-joint G1, actuators, action term, commands,
resets, terminations and start-up randomization. This module only adapts it to the surface the
official SuperMimic runner reads (the same surface ``il_env.G1TrackingEnv`` exposes):

  * the full state (root pose and velocity, joint positions and velocities) in the wxyz / env-relative
    conventions of the algorithm;
  * forward kinematics built from the MuJoCo model that the Newton solver itself simulates;
  * the world-model context: the stock task randomizes the torso mass, so that scale is the context;
  * the state-only reward and fall rule of :mod:`flat_task`, used inside world-model rollouts. The real
    environment keeps the stock reward (it is only logged).
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from types import SimpleNamespace

TASK = "Isaac-Velocity-Flat-G1"
FK_BODIES = ("pelvis", "torso_link", "left_ankle_roll_link", "right_ankle_roll_link")
JOINT_GROUPS = {
    "arm": (".*_shoulder_.*", ".*_elbow_.*"),
    "waist": ("torso_joint",),
    "finger": (".*_(zero|one|two|three|four|five|six)_joint",),
}


@dataclass
class StockTaskCfg:
    """Settings of the state-only reward and fall rule used in world-model rollouts."""

    reward_set: str = "isaaclab"
    reward_mult: dict = field(default_factory=dict)
    termination_penalty: float = 200.0
    reset_height: float = 0.74  # [m] nominal root height; replaced by the measured standing height
    fall_height: float = 0.4  # [m]
    fall_tilt: float = 0.8  # 1 - cos(tilt)
    mass_scale_range: tuple = (1 / 1.25, 1.25)  # stock add_base_mass (log-uniform scale of the torso mass)


def launch_stock(parser: argparse.ArgumentParser, argv: list[str]):
    """Parse ``argv``, resolve the stock task config and enter the simulation runtime.

    Returns:
        ``(context manager, env_cfg, agent_cfg, args)``.
    """
    import warp as wp

    wp.config.enable_backward = False
    from isaaclab.app import add_launcher_args, launch_simulation

    import isaaclab_tasks  # noqa: F401
    from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

    add_launcher_args(parser)
    args, rest = setup_preset_cli(parser, argv)
    if hasattr(args, "headless"):
        args.headless = True
    sys.argv = [sys.argv[0]] + list(rest)
    env_cfg, agent_cfg = resolve_task_config(TASK, "rsl_rl_cfg_entry_point")
    return launch_simulation(env_cfg, args), env_cfg, agent_cfg, args


def install_sim_context():
    """Make the official ``SimContext.from_env`` describe this env by its torso mass scale."""
    from supermimic.sim_context import SimContext, SimContextSpec

    if getattr(SimContext, "_stock_g1", False):
        return

    class TorsoMassSpec(SimContextSpec):
        name = "torso_mass_scale"
        dim = 1

        def bind(self, env):
            return [tuple(env.task_cfg.mass_scale_range)]

        def read(self, env):
            return env.mass_scale

    original = SimContext.from_env.__func__

    def from_env(cls, env):
        if isinstance(env, StockG1Env):
            spec = TorsoMassSpec()
            return cls([spec], spec.bind(env)).to(env.device)
        return original(cls, env)

    SimContext.from_env = classmethod(from_env)
    SimContext._stock_g1 = True


def _wxyz(q):
    return q[..., [3, 0, 1, 2]]


class StockG1Env:
    """The stock task behind the surface of the official runner.

    Args:
        env: The unwrapped ``ManagerBasedRLEnv`` of ``Isaac-Velocity-Flat-G1`` on the Newton backend.
        task_cfg: Settings of the state-only reward and fall rule.
    """

    def __init__(self, env, task_cfg: StockTaskCfg):
        import mujoco
        import torch
        from flat_task import FlatTask
        from isaaclab_newton.physics import NewtonManager
        from supermimic.vendor.forward_kinematics import ForwardKinematics
        from supermimic.vendor.lab_math import quat_apply_inverse

        install_sim_context()
        self._torch, self._quat_apply_inverse = torch, quat_apply_inverse
        self.env, self.task_cfg = env, task_cfg
        self.device = dev = env.device
        self.robot = r = env.scene["robot"]
        self.num_envs = N = env.num_envs
        self.joint_names = list(r.joint_names)
        self.num_actions = J = len(self.joint_names)
        self.step_dt = env.step_dt
        self.max_episode_length = env.max_episode_length
        self.env_origins = env.scene.env_origins
        d = r.data

        # ---- forward kinematics from the MuJoCo model the solver simulates (one world)
        mj = NewtonManager._solver.mj_model
        hinge = [j for j in range(mj.njnt) if mj.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
        mj_joints = [mj.joint(j).name for j in hinge]
        assert len(hinge) == J and all(m.endswith(n) for m, n in zip(mj_joints, self.joint_names)), mj_joints
        mj_bodies = [mj.body(b).name for b in range(1, mj.nbody)]
        rows = []
        for n in FK_BODIES:
            hit = [i for i, m in enumerate(mj_bodies) if m.endswith("_" + n) or m == n]
            assert len(hit) == 1, (n, hit)
            rows.append(hit[0])
        assert rows[0] == 0, "pelvis has to be the free-joint root"
        self.fk = ForwardKinematics(
            mj,
            torch.arange(1, mj.nbody),
            torch.tensor([int(mj.jnt_qposadr[j]) for j in hinge]),
            torch.tensor(rows),
            device=dev,
        )
        self._fk_sim_bodies = [list(r.body_names).index(n) for n in FK_BODIES]
        self._torso = list(r.body_names).index("torso_link")

        # ---- constants of the robot
        self.default_joint_pos = d.default_joint_pos.torch[0].clone()
        lim = d.soft_joint_pos_limits.torch[0].clone()
        term = env.action_manager.get_term(env.action_manager.active_terms[0])
        scale = torch.as_tensor(term._scale if hasattr(term, "_scale") else term.scale, device=dev, dtype=torch.float)
        self.action_scale = scale.expand(J).clone() if scale.dim() == 0 else scale.reshape(-1, J)[0].clone()
        self.action_offset = term._offset[0].clone()
        self.mass_scale = (
            (d.body_mass.torch[:, self._torso] / d.default_mass.torch[:, self._torso]).reshape(N, 1).clone()
        )

        # ---- standing measurement: root and foot-link heights with the default pose held
        env.reset()
        zero = torch.zeros(N, J, device=dev)
        for _ in range(40):
            env.step(zero)
        up = d.root_link_pos_w.torch[:, 2] > 0.5
        task_cfg.reset_height = float(d.root_link_pos_w.torch[up, 2].median())
        feet = [list(r.body_names).index(n) for n in FK_BODIES[2:]]
        foot_rest = d.body_link_pos_w.torch[up][:, feet, 2].median(0).values.clone()
        print(
            f"[stock] standing: {int(up.sum())}/{N} upright, root z {task_cfg.reset_height:.3f} m, "
            f"foot link z {foot_rest.tolist()}",
            flush=True,
        )

        self.task = FlatTask(
            task_cfg,
            self.joint_names,
            list(FK_BODIES),
            lim,
            self.default_joint_pos,
            self.action_scale,
            d.joint_stiffness.torch[0].clone(),
            d.joint_damping.torch[0].clone(),
            d.joint_effort_limits.torch[0].clone(),
            foot_rest,
            self.step_dt,
            joint_groups=JOINT_GROUPS,
        )

        # ---- what the official runner / representation read through env.unwrapped
        self.cfg = SimpleNamespace(decimation=env.cfg.decimation)
        self.scene = {
            "robot": SimpleNamespace(
                data=SimpleNamespace(
                    default_joint_pos=self.default_joint_pos[None].expand(N, J),
                    soft_joint_pos_limits=lim[None].expand(N, J, 2),
                ),
                num_joints=J,
            )
        }
        motion_term = SimpleNamespace(
            motion=SimpleNamespace(fk=self.fk),
            cfg=SimpleNamespace(sampling_mode="none"),
            time_steps=torch.zeros(N, dtype=torch.long, device=dev),
            motion_anchor_body_index=0,
        )
        self.command_manager = SimpleNamespace(get_term=lambda name: motion_term)
        self.termination_manager = SimpleNamespace(terminated=torch.zeros(N, dtype=torch.bool, device=dev))
        self.action_manager = _ActionView(
            env, SimpleNamespace(scale=self.action_scale[None], _offset=self.action_offset[None])
        )
        self.unwrapped = self
        self.fk_check()
        obs, _ = self.reset()
        # the state read right after a reset has to be the reset state (not the pre-reset one)
        z = obs["full_state"][:, 2]
        print(
            f"[stock] root z right after reset: min {float(z.min()):.3f} max {float(z.max()):.3f} m "
            f"(spawn height {env.cfg.scene.robot.init_state.pos[2]:.3f})",
            flush=True,
        )

    # ------------------------------------------------------------ state

    def full_state(self):
        torch, d = self._torch, self.robot.data
        return torch.cat(
            [
                d.root_link_pos_w.torch - self.env_origins,
                _wxyz(d.root_link_quat_w.torch),
                d.joint_pos.torch,
                d.root_link_lin_vel_w.torch,
                d.root_link_ang_vel_w.torch,
                d.joint_vel.torch,
            ],
            -1,
        )

    def fk_check(self):
        """Forward kinematics against the simulator's body positions [m] (printed once)."""
        d, J = self.robot.data, self.num_actions
        full = self.full_state()
        pos = self.fk(
            full[:, :3],
            full[:, 3:7],
            full[:, 7 : 7 + J],
            full[:, 7 + J : 10 + J],
            full[:, 10 + J : 13 + J],
            full[:, 13 + J :],
        )[0]
        sim = d.body_link_pos_w.torch[:, self._fk_sim_bodies] - self.env_origins[:, None]
        err = (pos - sim).norm(dim=-1)
        self.fk_error = float(err.max())
        print(
            f"[stock] forward kinematics vs simulator: max {self.fk_error * 1e3:.3f} mm, "
            f"mean {float(err.mean()) * 1e3:.3f} mm over {tuple(err.shape)}",
            flush=True,
        )

    def _observations(self):
        torch, J = self._torch, self.num_actions
        full = self.full_state()
        q = full[:, 3:7]
        g = torch.tensor([0.0, 0.0, -1.0], device=self.device).expand(self.num_envs, 3)
        actor = torch.cat(
            [
                self._quat_apply_inverse(q, g),
                self._quat_apply_inverse(q, full[:, 10 + J : 13 + J]),
                full[:, 7 : 7 + J] - self.default_joint_pos,
                full[:, 13 + J :],
                self.env.action_manager.action,
            ],
            -1,
        )
        command = self.env.command_manager.get_command("base_velocity")[:, :3].clone()
        return {"full_state": full, "goal": command, "actor": actor}

    # ------------------------------------------------------------ RslRlVecEnvWrapper-like surface

    def reset(self):
        self.env.reset()
        self.obs_buf = self._observations()
        return self.obs_buf, {}

    def get_observations(self):
        return self.obs_buf

    def step(self, actions):
        _, rew, terminated, truncated, _ = self.env.step(actions)
        self.termination_manager.terminated = terminated
        self.obs_buf = self._observations()
        return self.obs_buf, rew, (terminated | truncated).float(), {"time_outs": truncated, "log": {}}

    def set_commands(self, command):
        """Fix the velocity command of every env (the env config must have heading commands off)."""
        term = self.env.command_manager.get_term("base_velocity")
        term.vel_command_b[:] = command
        term.is_standing_env[:] = False
        term.time_left[:] = 1e9

    def close(self):
        pass


class _ActionView:
    def __init__(self, env, term):
        self._env, self._term = env, term
        self.active_terms = ["joint_pos"]

    @property
    def action(self):
        return self._env.action_manager.action

    def get_term(self, name):
        return self._term
