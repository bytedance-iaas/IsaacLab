# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Cross-check the Isaac Lab port against official mjlab, run in the official (mjlab) venv.

Reads a batch dumped by verify.py (states S, actions A, next states S1 from an Isaac Lab backend) and
compares, using mjlab's own SuperMimic-GenCoord-G1 environment and code:
  * constants: default joint positions, action scale, soft joint limits;
  * the motion arrays: official csv_to_npz arithmetic vs the port's npz;
  * forward kinematics: official MotionCommand FK vs the port's FK construction, on the same states;
  * physics: from the same state and action, one control step in mjlab (MuJoCo Warp) vs the Isaac Lab
    backend's next state (randomization off, foot friction 1.0 on both sides).

usage (official venv): python ref_check.py --batch runs/verify_physx/batch.pt --out runs/verify_physx/ref_check.json
"""

from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import os
import re
import sys

# the port's own "supermimic" package sits next to this file; use the official one
sys.path = [p for p in sys.path if os.path.abspath(p or ".") != os.path.dirname(os.path.abspath(__file__))]

import mjlab.tasks  # noqa: F401, E402
import numpy as np
import supermimic.tasks  # noqa: F401
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
from mjlab.utils.lab_api.math import quat_error_magnitude

_ROOT = os.environ.get("SMPORT_ROOT", os.path.expanduser("~/smport"))
ap = argparse.ArgumentParser()
ap.add_argument("--batch", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--port_code", default=os.path.dirname(os.path.abspath(__file__)))
ap.add_argument("--npz_dir", default=os.path.join(_ROOT, "motions"))
ap.add_argument("--csv_dir", default=os.environ.get("SMPORT_CSV", os.path.join(_ROOT, "lafan1_g1_csv")))
args = ap.parse_args()
dev = "cuda:0"
B = torch.load(args.batch)
S, A, S1, D = (B[k].to(dev) for k in ("S", "A", "S1", "done"))
T, N, _ = S.shape
J = A.shape[-1]
res: dict = {"batch": args.batch}

files = sorted(glob.glob(os.path.join(args.npz_dir, "*.npz")))
cfg = load_env_cfg("SuperMimic-GenCoord-G1", play=False)
cfg.commands["motion"].motion_file = files
cfg.commands["motion"].sampling_mode = "uniform"
cfg.events = {}  # no randomization, as verify.py
cfg.scene.num_envs = N
env = ManagerBasedRlEnv(cfg=cfg, device=dev)
env.reset()
robot = env.scene["robot"]
cmd = env.command_manager.get_term("motion")

# constants
term = env.action_manager.get_term(env.action_manager.active_terms[0])
res["default_joint_pos_max_abs_diff"] = float((term._offset[0] - B["default_joint_pos"].to(dev)).abs().max())
res["action_scale_max_abs_diff"] = float((term.scale.reshape(-1)[:J] - B["action_scale"].to(dev)).abs().max())
res["soft_limits_max_abs_diff"] = float((robot.data.soft_joint_pos_limits[0] - B["soft_limits"].to(dev)).abs().max())
res["joint_names_equal"] = list(robot.joint_names) == list(cmd.motion.fk.joint_names)

# motion arrays: official csv_to_npz MotionLoader vs the port's npz (first 3 clips)
from mjlab.scripts.csv_to_npz import MotionLoader as CsvLoader  # noqa: E402

jn = list(robot.joint_names)
md, md_field = [], {}
for f in files[:3]:
    name = os.path.splitext(os.path.basename(f))[0]
    m = CsvLoader(os.path.join(args.csv_dir, name + ".csv"), jn, 30.0, 50.0, dev)
    z = np.load(f)
    for k, v in (
        ("joint_pos", m.motion_dof_poss),
        ("joint_vel", m.motion_dof_vels),
        ("root_pos_w", m.motion_base_poss),
        ("root_quat_w", m.motion_base_rots),
        ("root_lin_vel_w", m.motion_base_lin_vels),
        ("root_ang_vel_w", m.motion_base_ang_vels),
    ):
        e = np.abs(z[k] - v.cpu().numpy())
        md.append(float(e.max()))
        md_field[k] = max(md_field.get(k, 0.0), float(e.max()))
        md_field[k + "_p99"] = max(md_field.get(k + "_p99", 0.0), float(np.quantile(e, 0.99)))
res["npz_vs_official_csv_to_npz_max_abs"] = max(md)
res["npz_vs_official_by_field"] = md_field

# FK: official (mjlab entity model) vs port construction (raw MJCF)
spec = importlib.util.spec_from_file_location(
    "port_fk", os.path.join(args.port_code, "supermimic/vendor/forward_kinematics.py")
)
port_fk_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(port_fk_mod)
import mujoco  # noqa: E402

mj = mujoco.MjModel.from_xml_path(os.path.join(_ROOT, "g1/g1.xml"))
hinge = [j for j in range(mj.njnt) if mj.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
names_mj = [mj.body(b).name for b in range(1, mj.nbody)]
rows = torch.tensor([names_mj.index(n) for n in cmd.cfg.body_names])
pfk = port_fk_mod.ForwardKinematics(
    mj, torch.arange(1, mj.nbody), torch.tensor([int(mj.jnt_qposadr[j]) for j in hinge]), rows, device=dev
)
s = S[10]
args_fk = (s[:, 0:3], s[:, 3:7], s[:, 7 : 7 + J], s[:, 7 + J : 10 + J], s[:, 10 + J : 13 + J], s[:, 13 + J :])
o, p = cmd.motion.fk(*args_fk), pfk(*args_fk)
res["fk_port_vs_official_max_pos_m"] = float((o[0] - p[0]).abs().max())
res["fk_port_vs_official_max_quat"] = float((o[1] - p[1]).abs().max())
res["fk_port_vs_official_max_linvel"] = float((o[2] - p[2]).abs().max())

# one control step in mjlab from the backend's states and actions
foot = [i for i, n in enumerate(robot.geom_names) if re.match(r"^(left|right)_foot[1-7]_collision$", n)]
gids = robot.indexing.geom_ids[foot]
gf = env.sim.model.geom_friction
if gf.dim() == 3:
    gf[:, gids, 0] = 1.0
else:
    gf[gids, 0] = 1.0
origins = env.scene.env_origins
stats = {k: [] for k in ("root_pos_mm", "root_rot_rad", "joint_pos_rad", "joint_vel_rad_s", "root_lin_vel_m_s")}
for k in range(5, T - 1):
    ok = D[k] == 0
    s, a, s1 = S[k], A[k], S1[k]
    root = torch.cat([s[:, 0:3] + origins, s[:, 3:7], s[:, 7 + J : 10 + J], s[:, 10 + J : 13 + J]], -1)
    robot.write_root_state_to_sim(root)
    robot.write_joint_state_to_sim(s[:, 7 : 7 + J], s[:, 13 + J :])
    env.action_manager.reset()
    env.sim.forward()
    env.action_manager.process_action(a)
    for _ in range(env.cfg.decimation):
        env.action_manager.apply_action()
        env.scene.write_data_to_sim()
        env.sim.step()
        env.scene.update(dt=env.physics_dt)
    env.sim.forward()
    d = robot.data
    pos = d.root_link_pos_w - origins
    stats["root_pos_mm"].append(1000 * (pos - s1[:, 0:3]).norm(dim=-1)[ok])
    stats["root_rot_rad"].append(quat_error_magnitude(d.root_link_quat_w, s1[:, 3:7])[ok])
    stats["joint_pos_rad"].append((d.joint_pos - s1[:, 7 : 7 + J]).abs().mean(-1)[ok])
    stats["joint_vel_rad_s"].append((d.joint_vel - s1[:, 13 + J :]).abs().mean(-1)[ok])
    stats["root_lin_vel_m_s"].append((d.root_link_lin_vel_w - s1[:, 7 + J : 10 + J]).norm(dim=-1)[ok])
res["one_step_mjlab_vs_backend"] = {
    k: dict(mean=float(torch.cat(v).mean()), median=float(torch.cat(v).median()), p90=float(torch.cat(v).quantile(0.9)))
    for k, v in stats.items()
}
# reference: how far one control step moves the state at all
mv = torch.cat([(1000 * (S1[k] - S[k])[:, 0:3].norm(dim=-1))[D[k] == 0] for k in range(5, T - 1)])
res["one_step_root_motion_mm_mean"] = float(mv.mean())
with open(args.out, "w") as f:
    json.dump(res, f, indent=1)
print("REFCHECK", json.dumps(res), flush=True)
os._exit(0)
