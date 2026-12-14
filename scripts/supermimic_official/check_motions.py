# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Check retargeted motion CSVs against the G1 the tracking task simulates.

The LAFAN1 clips cannot be redistributed, so the tracking task reads motions the user retargets. This
reports whether such a file is in the layout and conventions the task assumes, and whether the pose it
describes is one the robot can hold: a wrong quaternion order or joint order passes the shape checks and
then trains against a robot lying on its side.

usage: python check_motions.py [--dir DIR] [--xml g1.xml] [--limit N]

Exits non-zero if any file fails. Every number it prints is measured from the file; the thresholds in
``CHECKS`` are calibrated against the 40 LAFAN1 clips the port was reproduced with, whose measured spread
was: root height median 0.355-0.778 m, 53-100% of frames in the height band, 0.00% of joint samples
outside the MJCF range in every clip, largest single-frame joint step 0.272-1.233 rad, lowest body
0.037-0.052 m off the ground. Falls and jumps are part of that set, so the bands are wide.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import CSV_DIR, CSV_JOINTS, G1_XML  # noqa: E402

# Thresholds. Each is a share of frames unless the name says otherwise.
CHECKS = {
    "quat_norm_tol": 1e-2,  # how far the root quaternion may be from unit length
    "root_height": (0.3, 1.3),  # [m] plausible pelvis height for a 29-DoF G1, falls included
    "root_height_share": 0.4,  # at least this share of frames must be inside that band
    "limit_share": 0.02,  # at most this share of joint samples may sit outside the MJCF range
    "ground_tol": 0.15,  # [m] how far the lowest body may sit from the ground, median over frames
    "jump_rad": 2.5,  # [rad] per-frame joint step that only a wrong frame rate explains; a warning
}


def _mujoco_model(xml: str):
    import mujoco

    mj = mujoco.MjModel.from_xml_path(xml)
    hinge = [j for j in range(mj.njnt) if mj.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    names = [mj.joint(j).name for j in hinge]
    ranges = np.array([mj.jnt_range[j] for j in hinge])
    return mj, names, ranges


def _lowest_body_height(mj, frames: np.ndarray) -> np.ndarray:
    """The lowest body-frame origin of each frame, from MuJoCo's own kinematics [m]."""
    import mujoco

    d = mujoco.MjData(mj)
    out = np.empty(len(frames))
    for i, frame in enumerate(frames):
        d.qpos[:3] = frame[:3]
        d.qpos[3:7] = frame[[6, 3, 4, 5]]  # the file's xyzw, MuJoCo's wxyz
        d.qpos[7:] = frame[7:]
        mujoco.mj_kinematics(mj, d)
        out[i] = d.xpos[1:, 2].min()
    return out


def check_file(path: str, mj, names: list[str], ranges: np.ndarray, sample: int) -> tuple[list[str], list[str]]:
    """The reasons ``path`` is not usable and the ones that only deserve a warning, each empty if there
    are none. Prints what it measured either way."""
    bad, warn = [], []
    motion = np.loadtxt(path, delimiter=",", ndmin=2)
    want = 7 + len(CSV_JOINTS)
    if motion.shape[1] != want:
        # Nothing below can be trusted once the layout is wrong.
        print(f"{os.path.basename(path)}: {motion.shape[1]} columns, needs {want}")
        return [f"{motion.shape[1]} columns instead of {want} (root position 3, root quaternion 4, joints)"], []
    if motion.shape[0] < 2:
        bad.append(f"{motion.shape[0]} frames, the loader needs at least 2")
    if not np.isfinite(motion).all():
        bad.append(f"{int((~np.isfinite(motion)).sum())} non-finite values")
        motion = np.nan_to_num(motion)

    norm = np.linalg.norm(motion[:, 3:7], axis=1)
    off_unit = float(np.abs(norm - 1.0).max())
    if off_unit > CHECKS["quat_norm_tol"]:
        bad.append(f"root quaternion is up to {off_unit:.3f} off unit length; is column 4-7 a quaternion?")

    lo, hi = CHECKS["root_height"]
    inside = float(((motion[:, 2] >= lo) & (motion[:, 2] <= hi)).mean())
    if inside < CHECKS["root_height_share"]:
        bad.append(
            f"only {inside:.0%} of frames have the root between {lo} and {hi} m "
            f"(median {np.median(motion[:, 2]):.2f} m); is the root position in metres, z up?"
        )

    joints = motion[:, 7:]
    out_of_range = float(((joints < ranges[:, 0]) | (joints > ranges[:, 1])).mean())
    if out_of_range > CHECKS["limit_share"]:
        bad.append(
            f"{out_of_range:.1%} of joint samples are outside the MJCF range; is the joint order "
            f"the one in CSV_JOINTS?"
        )

    jump = float(np.abs(np.diff(joints, axis=0)).max()) if len(joints) > 1 else 0.0
    if jump > CHECKS["jump_rad"]:
        # A warning, not a failure: the reference clips reach 1.233 rad between frames, so this only
        # separates a frame rate that is plainly wrong from a fast motion once it is far above that.
        warn.append(f"one joint moves {jump:.2f} rad between neighbouring frames; is the file 30 fps?")

    idx = np.arange(0, len(motion), max(1, len(motion) // sample))
    ground = _lowest_body_height(mj, motion[idx])
    ground_med = float(np.median(np.abs(ground)))
    if ground_med > CHECKS["ground_tol"]:
        bad.append(
            f"the lowest body sits {ground_med:.2f} m from the ground over the clip; is the root "
            f"quaternion xyzw, and the joint order CSV_JOINTS?"
        )

    print(
        f"{os.path.basename(path):28s} frames {motion.shape[0]:6d}  root z median {np.median(motion[:, 2]):.3f} m"
        f"  in band {inside:5.0%}  out of limits {out_of_range:5.2%}  max step {jump:.3f} rad"
        f"  ground offset {ground_med:.3f} m"
    )
    return bad, warn


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=CSV_DIR, help="directory of retargeted CSVs")
    ap.add_argument("--xml", default=G1_XML, help="the G1 MJCF the task simulates")
    ap.add_argument("--limit", type=int, default=0, help="check at most this many files")
    ap.add_argument("--sample", type=int, default=200, help="frames per clip used for the ground check")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.dir, "*.csv")))
    if args.limit:
        files = files[: args.limit]
    if not files:
        print(f"no CSV in {args.dir}")
        return 1
    mj, names, ranges = _mujoco_model(args.xml)
    if names != CSV_JOINTS:
        print(f"{args.xml} has joints {names}, not CSV_JOINTS")
        return 1

    failed, warned = {}, {}
    for path in files:
        bad, warn = check_file(path, mj, names, ranges, args.sample)
        if bad:
            failed[path] = bad
        if warn:
            warned[path] = warn
    print(f"\n{len(files) - len(failed)}/{len(files)} usable")
    for label, found in (("", failed), (" (warning)", warned)):
        for path, reasons in found.items():
            print(f"\n{os.path.basename(path)}{label}:")
            for reason in reasons:
                print(f"  - {reason}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
