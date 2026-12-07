# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Settings of mjlab's SuperMimic-GenCoord-G1 task, collected in one dataclass (no simulator imports)."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TrackCfg:
    """What mjlab's SuperMimic-GenCoord-G1 task fixes, in one place."""

    physics: str = "physx"  # "physx" | "newton"
    num_envs: int = 4096
    device: str = "cuda:0"
    g1_xml: str = ""
    g1_usd: str = ""
    motion_files: list = field(default_factory=list)
    # sim (tracking_env_cfg.py: MujocoCfg(timestep=0.005, iterations=10, ls_iterations=20), decimation=4)
    physics_dt: float = 0.005
    decimation: int = 4
    episode_length_s: float = 10.0
    mj_iterations: int = 10
    mj_ls_iterations: int = 20
    njmax: int = 250
    nconmax: int = 35
    # motion command (tracking_env_cfg.py)
    anchor_body: str = "pelvis"  # gencoord_env_cfg overrides torso_link -> pelvis
    pose_range: dict = field(
        default_factory=lambda: {
            "x": (-0.05, 0.05),
            "y": (-0.05, 0.05),
            "z": (-0.01, 0.01),
            "roll": (-0.1, 0.1),
            "pitch": (-0.1, 0.1),
            "yaw": (-0.2, 0.2),
        }
    )
    velocity_range: dict = field(
        default_factory=lambda: {
            "x": (-0.5, 0.5),
            "y": (-0.5, 0.5),
            "z": (-0.2, 0.2),
            "roll": (-0.52, 0.52),
            "pitch": (-0.52, 0.52),
            "yaw": (-0.78, 0.78),
        }
    )
    joint_position_range: tuple = (-0.1, 0.1)
    sampling_mode: str = "external"  # train.py: runner "return" -> "external"; play: "start"
    # rewards (tracking_env_cfg.py, gencoord_env_cfg: self_collisions popped, joint_limit -2)
    rewards: dict = field(
        default_factory=lambda: {
            "motion_global_root_pos": (0.5, 0.3),
            "motion_global_root_ori": (0.5, 0.4),
            "motion_body_pos": (1.0, 0.3),
            "motion_body_ori": (1.0, 0.4),
            "motion_body_lin_vel": (1.0, 1.0),
            "motion_body_ang_vel": (1.0, 3.14),
            "action_rate_l2": (-0.1, None),
            "joint_limit": (-2.0, None),
        }
    )
    # terminations (ee_body_pos popped by gencoord_env_cfg)
    anchor_pos_threshold: float = 0.25
    anchor_ori_threshold: float = 0.8
    # domain randomization events kept by gencoord_env_cfg (all mode="startup")
    foot_friction_range: tuple = (0.3, 1.2)
    com_ranges: tuple = ((-0.025, 0.025), (-0.05, 0.05), (-0.05, 0.05))
    encoder_bias_range: tuple = (-0.01, 0.01)
    randomize: bool = True
    nominal_foot_friction: float = 1.0  # used when randomize=False (evaluation)
    play: bool = False
    newton_min_mu: float = 0.3  # Newton/MuJoCo Warp went NaN with 0 and 0.01; ground and non-foot shapes get this
    debug_skip: str = ""  # comma list: com,friction (diagnostics only)
