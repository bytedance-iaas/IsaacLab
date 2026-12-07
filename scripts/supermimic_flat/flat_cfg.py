# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Settings of the G1 flat-ground velocity task trained with SuperMimic (no simulator imports).

The robot side (model, actuators, action scale, control period, randomized quantities) is the official
SuperMimic-GenCoord-G1 one, so a world model trained on motion tracking stays valid. The task side
(commands, rewards, terminations, resets) follows Isaac Lab's ``G1FlatEnvCfg``.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field

sys.path.insert(
    0,
    os.environ.get(
        "SM_OFFICIAL_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "supermimic_official")
    ),
)
from port_cfg import TrackCfg  # noqa: E402


@dataclass
class FlatCfg(TrackCfg):
    """G1 flat velocity task on top of the official robot settings."""

    episode_length_s: float = 20.0
    # commands (G1FlatEnvCfg: UniformVelocityCommand, resampled every 10 s, 2% standing envs)
    lin_vel_x_range: tuple = (0.0, 1.0)  # [m/s], yaw frame
    lin_vel_y_range: tuple = (-0.5, 0.5)  # [m/s], yaw frame
    ang_vel_z_range: tuple = (-1.0, 1.0)  # [rad/s], world frame
    command_resample_s: float = 10.0
    standing_frac: float = 0.02
    # reset (G1FlatEnvCfg: default joint pose, random yaw, root velocity in +-0.5)
    reset_height: float = 0.76  # [m] KNEES_BENT_KEYFRAME
    reset_vel_range: float = 0.5  # [m/s] and [rad/s], all six root velocity components
    # fall (replaces the torso contact termination, which needs a contact sensor)
    fall_height: float = 0.45  # [m] root below this is a fall
    fall_tilt: float = 0.8  # 1 - cos(tilt) above this is a fall (the official tracking threshold)
    # reward set: "isaaclab" = state-only version of G1FlatEnvCfg rewards; "paper" = SuperMimic Table A.6
    reward_set: str = "isaaclab"
    reward_mult: dict = field(default_factory=dict)  # per-term multipliers (ablations)
    termination_penalty: float = 200.0  # isaaclab set only
