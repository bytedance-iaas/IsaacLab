# Copyright (c) 2024-2025, Muammer Bay (LycheeAI), Louis Le Lay
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

# resolved when the scene is built: importing the spawner here would load USD before the simulator starts
_SPAWN_FUNC = f"{__name__.rsplit('.', 2)[0]}.urdf_spawn:spawn_from_urdf_with_fixed_root_joint"

TEMPLATE_ASSETS_DATA_DIR = Path(__file__).resolve().parent

# Link prim paths below the robot prim. The Isaac Sim 6 URDF importer nests the links along the kinematic
# chain under ``Geometry``; frame transformers need the full path.
SO_ARM100_BASE_LINK_PATH = "Geometry/base"
SO_ARM100_GRIPPER_LINK_PATH = "Geometry/base/shoulder/upper_arm/lower_arm/wrist/gripper"

##
# Configuration
##

SO_ARM100_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        func=_SPAWN_FUNC,
        fix_base=True,
        asset_path=f"{TEMPLATE_ASSETS_DATA_DIR}/urdf/so_arm100.urdf",
        activate_contact_sensors=False,  # set as false while waiting for capsule implementation
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            max_depenetration_velocity=5.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=0,
        ),
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0, damping=0)
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        rot=(0.0, 0.0, 0.7071, 0.7071),  # x, y, z, w
        joint_pos={
            "shoulder_pan": 0.0,
            "shoulder_lift": 1.57,
            "elbow_flex": -1.57,
            "wrist_flex": 1.0,
            "wrist_roll": -1.57,
            "gripper": 0.0,
        },
        # Set initial joint velocities to zero
        joint_vel={".*": 0.0},
    ),
    actuators={
        # Shoulder Pan      moves: ALL masses                   (~0.8kg total)
        # Shoulder Lift     moves: Everything except base       (~0.65kg)
        # Elbow             moves: Lower arm, wrist, gripper    (~0.38kg)
        # Wrist Pitch       moves: Wrist and gripper            (~0.24kg)
        # Wrist Roll        moves: Gripper assembly             (~0.14kg)
        # Jaw               moves: Only moving jaw              (~0.034kg)
        "arm": ImplicitActuatorCfg(
            joint_names_expr=["shoulder_.*", "elbow_flex", "wrist_.*"],
            joint_effort_limit=1.9,
            joint_velocity_limit=1.5,
            stiffness={
                "shoulder_pan": 200.0,  # Highest - moves all mass
                "shoulder_lift": 170.0,  # Slightly less than rotation
                "elbow_flex": 120.0,  # Reduced based on less mass
                "wrist_flex": 80.0,  # Reduced for less mass
                "wrist_roll": 50.0,  # Low mass to move
            },
            damping={
                "shoulder_pan": 80.0,
                "shoulder_lift": 65.0,
                "elbow_flex": 45.0,
                "wrist_flex": 30.0,
                "wrist_roll": 20.0,
            },
        ),
        "gripper": ImplicitActuatorCfg(
            joint_names_expr=["gripper"],
            joint_effort_limit=2.5,  # Increased from 1.9 to 2.5 for stronger grip
            joint_velocity_limit=1.5,
            stiffness=60.0,  # Increased from 25.0 to 60.0 for more reliable closing
            damping=20.0,  # Increased from 10.0 to 20.0 for stability
        ),
    },
    soft_joint_pos_limit_factor=1.0,
)
"""Configuration of SO-ARM robot arm."""
