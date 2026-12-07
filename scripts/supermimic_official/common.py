# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Shared start-up for the Isaac Lab port of official SuperMimic: paths, motions, simulator launch."""

from __future__ import annotations

import argparse
import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# Data root: g1/g1.xml (mjlab's G1 MJCF), g1_usd/ (its USD from convert_g1.py), motions/ (npz cache).
ROOT = os.environ.get("SMPORT_ROOT", os.path.expanduser("~/smport"))
G1_XML = os.path.join(ROOT, "g1", "g1.xml")
G1_USD = os.path.join(ROOT, "g1_usd", "g1", "g1.usda")
# LAFAN1 clips retargeted to the 29-DoF G1, one CSV per clip.
CSV_DIR = os.environ.get("SMPORT_CSV", os.path.join(ROOT, "lafan1_g1_csv"))
NPZ_DIR = os.path.join(ROOT, "motions")

# Joint order of mjlab's csv_to_npz.py (Unitree SDK order = MJCF order of g1.xml)
CSV_JOINTS = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]


def base_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--physics", choices=["physx", "newton"], default="physx")
    ap.add_argument("--num_envs", type=int, default=4096)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--motions", default="", help="comma-separated substrings of clip names to keep")
    return ap


def motion_files(keep: str = "") -> list[str]:
    """npz clips converted once from the LAFAN1 G1 CSVs with mjlab's csv_to_npz arithmetic."""
    import numpy as np
    from supermimic.vendor.motion import csv_to_npz_arrays

    os.makedirs(NPZ_DIR, exist_ok=True)
    out = []
    for csv in sorted(glob.glob(os.path.join(CSV_DIR, "*.csv"))):
        name = os.path.splitext(os.path.basename(csv))[0]
        if keep and not any(k in name for k in keep.split(",")):
            continue
        npz = os.path.join(NPZ_DIR, name + ".npz")
        if not os.path.exists(npz):
            arrays = csv_to_npz_arrays(csv, CSV_JOINTS)
            np.savez(npz + ".part.npz", **arrays)
            os.replace(npz + ".part.npz", npz)
        out.append(npz)
    return out


def launch(args, num_envs: int | None = None, **cfg_overrides):
    """Enter the Isaac Lab runtime (Kit for PhysX, kitless for Newton) and build the env config."""
    import warp as wp

    wp.config.enable_backward = False
    from isaaclab.app import add_launcher_args, launch_simulation

    p2 = argparse.ArgumentParser()
    add_launcher_args(p2)
    largs, _ = p2.parse_known_args([])
    largs.device = args.device
    largs.headless = True

    from port_cfg import TrackCfg

    cfg = TrackCfg(
        physics=args.physics,
        num_envs=num_envs or args.num_envs,
        device=args.device,
        g1_xml=G1_XML,
        g1_usd=G1_USD,
        **cfg_overrides,
    )
    sim_cfg = _probe_sim_cfg(cfg)
    return launch_simulation(sim_cfg, largs), cfg


def _probe_sim_cfg(cfg):
    import isaaclab.sim as sim_utils

    if cfg.physics == "newton":
        from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

        physics = NewtonCfg(solver_cfg=MJWarpSolverCfg())
    else:
        from isaaclab_physx.physics import PhysxCfg

        physics = PhysxCfg()
    return sim_utils.SimulationCfg(dt=cfg.physics_dt, device=cfg.device, physics=physics)
