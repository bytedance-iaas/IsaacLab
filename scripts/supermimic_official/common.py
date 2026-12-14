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

# Robot model of the 29-DoF G1: g1/g1.xml (mjlab's MJCF) and g1_usd/ (its USD from convert_g1.py). Both ship in
# ``assets/`` next to this file; ``SMPORT_ROOT`` overrides that with a directory of the same layout.
ASSETS = os.path.join(HERE, "assets")
# Writable root: the npz cache and, by default, the motion CSVs the user brings. Never needs the robot model.
ROOT = os.environ.get("SMPORT_ROOT", os.path.expanduser("~/smport"))


def _asset(*parts: str) -> str:
    """The shipped robot file, unless ``SMPORT_ROOT`` holds one at the same relative path."""
    override = os.path.join(ROOT, *parts)
    return override if os.path.exists(override) else os.path.join(ASSETS, *parts)


G1_XML = _asset("g1", "g1.xml")
G1_USD = _asset("g1_usd", "g1", "g1.usda")
# Motion clips retargeted to the 29-DoF G1, one CSV per clip (user-provided, any source matching the contract).
CSV_DIR = os.environ.get("SMPORT_CSV", os.path.join(ROOT, "motions_csv"))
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
    ap.add_argument(
        "--skip_motion_check",
        action="store_true",
        help="convert and train on motion CSVs even when check_motions.py rejects them",
    )
    return ap


def _check_new_csvs(csvs: list[str]) -> None:
    """Refuse the CSVs in ``csvs`` that ``check_motions.py`` would refuse, with its reasons."""
    import check_motions  # here and not at module level: check_motions imports from this module

    mj, names, ranges = check_motions._mujoco_model(G1_XML)
    if names != CSV_JOINTS:
        raise SystemExit(f"{G1_XML} has joints {names}, not CSV_JOINTS")
    failed = {}
    for path in csvs:
        bad, warn = check_motions.check_file(path, mj, names, ranges, sample=200)
        for reason in warn:
            print(f"{os.path.basename(path)} (warning): {reason}")
        if bad:
            failed[path] = bad
    if failed:
        lines = [f"{os.path.basename(path)}: " + "; ".join(reasons) for path, reasons in failed.items()]
        raise SystemExit(
            "motion data failed validation (--skip_motion_check converts it anyway):\n  " + "\n  ".join(lines)
        )


def motion_files(keep: str = "", check: bool = True) -> list[str]:
    """npz clips converted once from the G1 motion CSVs with mjlab's csv_to_npz arithmetic.

    No motion data ships with the image: the user puts one CSV per clip under ``CSV_DIR`` (the format and
    how to produce it are in ``scripts/supermimic_flat/README.md``). Each CSV is checked against
    ``check_motions.py`` the first time it is converted, so already-converted clips cost nothing;
    ``check=False`` (the ``--skip_motion_check`` flag) converts without checking.
    """
    import numpy as np
    from supermimic.vendor.motion import csv_to_npz_arrays

    os.makedirs(NPZ_DIR, exist_ok=True)
    new, out = [], []
    for csv in sorted(glob.glob(os.path.join(CSV_DIR, "*.csv"))):
        name = os.path.splitext(os.path.basename(csv))[0]
        if keep and not any(k in name for k in keep.split(",")):
            continue
        npz = os.path.join(NPZ_DIR, name + ".npz")
        if not os.path.exists(npz):
            new.append((csv, npz))
        out.append(npz)
    if not out:
        matching = f" whose name contains one of --motions {keep!r}" if keep else ""
        raise SystemExit(
            f"no motion CSV under {CSV_DIR}{matching}.\n"
            "The tracking task trains on motion data you provide; none ships with the image. Put one CSV per"
            " clip in that directory (or point SMPORT_CSV at another one) -- the format, an example and ways"
            " to obtain data are in QUICKSTART.md and scripts/supermimic_flat/README.md."
        )
    if new and check:
        _check_new_csvs([csv for csv, _ in new])
    for csv, npz in new:
        arrays = csv_to_npz_arrays(csv, CSV_JOINTS)
        np.savez(npz + ".part.npz", **arrays)
        os.replace(npz + ".part.npz", npz)
    return out


def neutral_motion() -> str:
    """A two-frame clip of the MJCF zero pose, written to the npz cache.

    The velocity tasks need a :class:`MotionLoader` only for its forward kinematics, which come from the
    MJCF and not from the clip: they call ``motion.fk`` with their own root pose and joint positions and
    never read a frame. This stands in for a reference clip so those tasks run without motion data, which
    the LAFAN1 clips cannot be redistributed as.
    """
    import numpy as np

    os.makedirs(NPZ_DIR, exist_ok=True)
    npz = os.path.join(NPZ_DIR, "neutral.npz")
    if not os.path.exists(npz):
        frames, joints = 2, len(CSV_JOINTS)
        arrays = dict(
            fps=np.array([50.0]),
            joint_names=np.array(CSV_JOINTS),
            joint_pos=np.zeros((frames, joints), dtype=np.float32),
            joint_vel=np.zeros((frames, joints), dtype=np.float32),
            root_pos_w=np.zeros((frames, 3), dtype=np.float32),
            root_quat_w=np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (frames, 1)),
            root_lin_vel_w=np.zeros((frames, 3), dtype=np.float32),
            root_ang_vel_w=np.zeros((frames, 3), dtype=np.float32),
        )
        np.savez(npz + ".part.npz", **arrays)
        os.replace(npz + ".part.npz", npz)
    return npz


def fk_motion(keep: str = "") -> list[str]:
    """The one clip a velocity task needs for its kinematic tree: ``keep``'s if such a CSV is there,
    otherwise :func:`neutral_motion`. A velocity task never depends on the clip's contents, so it must run
    whatever motion data the user does or does not have. Motion tracking calls :func:`motion_files`
    instead, so it still fails when the clips are missing."""
    found = sorted(glob.glob(os.path.join(CSV_DIR, "*.csv")))
    if keep:
        found = [p for p in found if any(k in os.path.basename(p) for k in keep.split(","))]
    clips = motion_files(keep) if found else []
    return clips[:1] or [neutral_motion()]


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
