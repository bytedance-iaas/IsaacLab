# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Training-free checks of the Isaac Lab layer under official SuperMimic.

1. joint / body order of the backend, mapping to the MJCF order
2. robot mass and joint limits against the MJCF
3. FK of the MJCF (official MotionLoader.body_state) against the simulator's body poses
4. official GenCoord representation: represent -> reconstruct_full_state round trip on simulator states
5. official apply_prediction with the "true" deltas of two consecutive simulator states
6. env reward / termination when replaying the reference with PD targets on the reference joints
7. env-side reward against the official imagination reward (tracking_reward) on the same states
8. raw simulator throughput
Also dumps a batch of (state, action, next state) for the cross-check against the official package.

usage: python verify.py --physics physx --out runs/verify_physx
"""

from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import base_parser, launch, motion_files  # noqa: E402

ap = base_parser()
ap.add_argument("--out", required=True)
args = ap.parse_args()
args.num_envs = min(args.num_envs, 1024)

ctx, cfg = launch(args, randomize=False, nominal_foot_friction=1.0, sampling_mode="uniform")
with ctx:
    import numpy as np
    import torch
    from il_env import G1TrackingEnv
    from supermimic.representations import create_representation
    from supermimic.vendor.lab_math import quat_error_magnitude

    torch.manual_seed(0)
    cfg.motion_files = motion_files(args.motions)
    # no RSI noise: states are exactly the reference
    cfg.pose_range, cfg.velocity_range, cfg.joint_position_range = {}, {}, (0.0, 0.0)
    env = G1TrackingEnv(cfg)
    dev, N, J = env.device, env.num_envs, env.num_actions
    os.makedirs(args.out, exist_ok=True)
    res: dict = {"physics": args.physics, "num_envs": N}

    # 1. orders
    res["sim_joint_order"] = list(env.robot.joint_names)
    res["canonical_joint_order"] = env.joint_names
    res["joint_order_identical"] = list(env.robot.joint_names) == env.joint_names
    res["sim_body_order"] = list(env.robot.body_names)
    res["mjcf_body_order"] = env.body_names_mj

    # 2. mass and limits
    d = env.robot.data
    mass_attr = getattr(d, "body_mass", None) or getattr(d, "default_mass", None)
    if mass_attr is not None:
        m = mass_attr.torch[0] if hasattr(mass_attr, "torch") else mass_attr[0]
        res["sim_total_mass"] = float(m.sum())
    res["mjcf_total_mass"] = float(env.mj_model.body_subtreemass[1])
    sim_lim = d.soft_joint_pos_limits.torch[0][env.j_sim]
    res["soft_limit_max_abs_diff_vs_mjcf"] = float((sim_lim - env.soft_joint_pos_limits).abs().max())
    res["default_joint_pos"] = env.default_joint_pos.tolist()
    res["action_scale"] = env.action_scale.tolist()
    res["shapes_per_foot"] = env.foot_shape_count

    obs, _ = env.reset()
    rep = create_representation(
        "gencoord",
        obs["full_state"].shape[-1],
        J,
        env.step_dt,
        cfg.decimation,
        env.default_joint_pos,
        actor_obs_mode="rep_state",
    ).to(dev)

    # replay the reference with PD targets on the reference joints, collect states
    def ref_action():
        q_ref = env.motion.joint_pos[env.time_steps]
        return (q_ref - env.action_offset) / env.action_scale

    S, A, S1, R, T, E = [], [], [], [], [], []
    fk_err_p, fk_err_q = [], []
    rew_env, rew_wm = [], []
    for k in range(60):
        s = env.get_observations()["full_state"].clone()
        a = ref_action()
        ts_before = env.time_steps.clone()
        rel_pos_before = env.body_pos_relative_w.clone()
        obs, r, done, ex = env.step(a)
        # 3. FK vs simulator, on post-step simulator state (before any reset write)
        p, q, v, w = env.root_state()
        jp, jv = env.joint_state()
        # (env.step already reset done envs; use the non-done ones)
        ok = done == 0
        if k > 0 and ok.any():
            fp, fq, fv, fw = env.motion.fk(p, q, jp, v, w, jv)
            bp, bq, bv, bw = env.body_state()
            fk_err_p.append(float((fp - bp)[ok].norm(dim=-1).max()))
            fk_err_q.append(float(quat_error_magnitude(fq, bq)[ok].max()))
        S.append(s)
        A.append(a)
        S1.append(env.full_state().clone())
        R.append(r)
        T.append(done)
        E.append(ts_before)
    res["fk_vs_sim_max_pos_err_m"] = max(fk_err_p)
    res["fk_vs_sim_max_rot_err_rad"] = max(fk_err_q)

    # 4. round trip
    s = torch.stack(S[5:]).flatten(0, 1)
    full_rt = rep.reconstruct_full_state(rep.extract_aux_state(s), rep.represent(s))
    res["represent_roundtrip_max_abs"] = float((full_rt - s).abs().max())

    # 5. apply_prediction with the true velocity deltas (Δv_b, Δw_b in the current root frame, Δvj)
    errs_p, errs_q = [], []
    for k in range(5, 59):
        ok = T[k] == 0
        s0, s1 = S[k][ok], S[k + 1][ok]
        r0, r1 = rep.represent(s0), rep.represent(s1)
        aux0 = rep.extract_aux_state(s0)
        from supermimic.vendor.lab_math import quat_apply_inverse

        q0 = aux0[:, 3:7]
        v1w, w1w = s1[:, 7 + J : 10 + J], s1[:, 10 + J : 13 + J]
        dv = quat_apply_inverse(q0, v1w) - r0[:, 4:7]
        dw = quat_apply_inverse(q0, w1w) - r0[:, 7:10]
        dvj = r1[:, 10 + J :] - r0[:, 10 + J :]
        aux1_hat, _ = rep.apply_prediction(aux0, r0, torch.cat([dv, dw, dvj], -1), env.step_dt)
        errs_p.append(float((aux1_hat[:, :3] - s1[:, :3]).norm(dim=-1).mean()))
        errs_q.append(float(quat_error_magnitude(aux1_hat[:, 3:7], s1[:, 3:7]).mean()))
    res["integration_with_true_deltas_root_pos_err_mm"] = 1000 * float(np.mean(errs_p))
    res["integration_with_true_deltas_root_rot_err_rad"] = float(np.mean(errs_q))

    # 6. reward/termination on reference replay
    Rt = torch.stack(R)
    res["replay_reward_per_step_normalized_mean"] = float((Rt / (env.step_dt * 5.0)).mean())
    res["replay_done_rate_per_step"] = float(torch.stack(T).mean())

    # 7. env reward vs official imagination reward (tracking_reward) on the same post-step states
    from supermimic.utils.tracking_reward import tracking_reward

    rep._soft_joint_pos_limits = env.soft_joint_pos_limits  # what rep.bind() sets
    rep.fk = env.motion.fk
    de, dw_ = [], []
    for k in range(6, 59):
        ok = (T[k] == 0) & (T[k - 1] == 0)
        s1 = S1[k][ok]
        aux1, r1 = rep.extract_aux_state(s1), rep.represent(s1)
        tgt = env.motion.body_state(E[k][ok])
        wm_r = tracking_reward(
            aux1,
            *rep.world_frame_bodies(aux1, r1),
            rep.joint_state(r1),
            A[k][ok],
            A[k - 1][ok],
            *tgt,
            env.soft_joint_pos_limits,
            env.step_dt,
        )
        de.append(float(R[k][ok].mean()))
        dw_.append(float(wm_r.mean()))
    res["env_reward_mean_normalized"] = float(np.mean(de)) / (env.step_dt * 5.0)
    res["imagination_reward_mean_normalized_same_states"] = float(np.mean(dw_)) / (env.step_dt * 5.0)
    res["reward_note"] = (
        "env re-anchors body targets to the robot anchor of the previous step (mjlab), imagination to the current one"
    )

    # 8. throughput
    torch.cuda.synchronize()
    t0 = time.time()
    n = 100
    for _ in range(n):
        env.step(ref_action())
    torch.cuda.synchronize()
    res["sim_env_steps_per_s"] = n * N / (time.time() - t0)

    with open(os.path.join(args.out, "verify.json"), "w") as f:
        json.dump(res, f, indent=1)
    torch.save(
        {
            "S": torch.stack(S).cpu(),
            "A": torch.stack(A).cpu(),
            "S1": torch.stack(S1).cpu(),
            "done": torch.stack(T).cpu(),
            "frames": torch.stack(E).cpu(),
            "default_joint_pos": env.default_joint_pos.cpu(),
            "action_scale": env.action_scale.cpu(),
            "soft_limits": env.soft_joint_pos_limits.cpu(),
        },
        os.path.join(args.out, "batch.pt"),
    )
    print("VERIFY", json.dumps({k: v for k, v in res.items() if not isinstance(v, list)}), flush=True)
    os._exit(0)
