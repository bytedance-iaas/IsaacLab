# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Evaluate the velocity-command channel of a SuperMimic policy as a flat-ground walking controller.

Every env gets one constant body-frame command [vx, vy, wz] for the whole episode; the policy only sees
that command (official velocity task, all envs in the velocity slot). The reference motion is used only
for the initial standing pose; tracking terminations are switched off, a fall is judged from the robot.

Reported per checkpoint: share of envs that never fall, mean planar velocity error and mean yaw-rate
error (after a settling time, over steps before a fall).

usage: python eval_velocity.py --physics newton --run runs/x [--ckpts all] [--seconds 10]
"""

from __future__ import annotations

import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import base_parser, launch, motion_files  # noqa: E402

ap = base_parser()
ap.add_argument("--run", required=True)
ap.add_argument("--out", default="")
ap.add_argument("--ckpts", default="all")
ap.add_argument("--seconds", type=float, default=10.0)
ap.add_argument("--settle", type=float, default=1.0, help="seconds excluded from the velocity errors")
ap.add_argument("--vx", default="0,1.0", help="range of the forward command, m/s")
ap.add_argument("--vy", default="-0.5,0.5")
ap.add_argument("--wz", default="-1.0,1.0")
ap.add_argument("--zero_frac", type=float, default=0.1, help="share of envs commanded to stand still")
ap.add_argument("--start_clip", default="", help="clip whose first frame is the start pose; default takes the first")
ap.add_argument("--fall_height", type=float, default=0.45, help="pelvis height below this is a fall, m")
ap.add_argument("--fall_tilt_deg", type=float, default=60.0)
ap.add_argument("--randomize", action="store_true", help="keep the training randomization (default nominal)")
ap.add_argument("--tag", default="")
args = ap.parse_args()
run = args.run

overrides = dict(randomize=True) if args.randomize else dict(randomize=False, nominal_foot_friction=1.0)
ctx, cfg = launch(
    args,
    num_envs=args.num_envs,
    play=True,
    sampling_mode="start",
    anchor_pos_threshold=1e9,
    anchor_ori_threshold=1e9,
    **overrides,
)
with ctx:
    import math

    import torch
    from il_env import G1TrackingEnv
    from supermimic.runners.supermimic_runner import SuperMimicRunnerCfg, build_actor, build_world_model
    from supermimic.tasks.task_spec import build_actor_obs_td, quat_apply_inverse

    torch.manual_seed(args.seed)
    cfg.motion_files = motion_files(args.motions)
    cfg.pose_range, cfg.velocity_range, cfg.joint_position_range = {}, {}, (0.0, 0.0)
    env = G1TrackingEnv(cfg)
    dev, N, J = env.device, env.num_envs, env.num_actions
    rcfg = SuperMimicRunnerCfg()
    wm = build_world_model(rcfg, env, dev)
    actor = build_actor(rcfg, wm, dev)
    actor.set_slot_mix({"motion": 0.0, "velocity": 1.0})
    rep = wm.representation

    names = env.motion.motion_names
    ends = env.motion.motion_ends
    starts = torch.cat([ends.new_zeros(1), ends[:-1]])
    ci = next((i for i, n in enumerate(names) if args.start_clip in n), None)
    if ci is None:
        raise SystemExit(f"--start_clip {args.start_clip!r} matches none of the loaded clips: {list(names)}")
    T = int(round(args.seconds / env.step_dt))
    assert int(ends[ci] - starts[ci]) > T + 2, "start clip shorter than the episode"
    settle = int(round(args.settle / env.step_dt))

    def rng(s):
        lo, hi = (float(x) for x in s.split(","))
        return lo, hi

    g = torch.Generator(device="cpu").manual_seed(args.seed)
    u = torch.rand(N, 3, generator=g)
    lo = torch.tensor([rng(args.vx)[0], rng(args.vy)[0], rng(args.wz)[0]])
    hi = torch.tensor([rng(args.vx)[1], rng(args.vy)[1], rng(args.wz)[1]])
    cmd = lo + u * (hi - lo)
    cmd[: int(N * args.zero_frac)] = 0.0
    cmd = cmd.to(dev)
    cos_tilt = math.cos(math.radians(args.fall_tilt_deg))
    down = torch.tensor([0.0, 0.0, -1.0], device=dev).expand(N, 3)

    def load(path):
        ck = torch.load(path, map_location=dev)
        wm.load_bundle(ck["world_model"])
        actor.load_state_dict(ck["actor"])
        actor.eval()
        return ck

    @torch.inference_mode()
    def evaluate():
        obs, _ = env.reset(forced_frames=starts[ci].expand(N).clone())
        alive = torch.ones(N, dtype=torch.bool, device=dev)
        fall_step = torch.full((N,), T, device=dev)
        e_lin = torch.zeros(N, device=dev)
        e_yaw = torch.zeros(N, device=dev)
        v_sum = torch.zeros(N, 3, device=dev)
        n = torch.zeros(N, device=dev)
        t0 = time.time()
        for t in range(T):
            full = obs["full_state"]
            td = build_actor_obs_td({"velocity": cmd}, rep.represent(full).unsqueeze(1))
            obs, _, done, _ = env.step(actor(td))
            assert not done.any(), "env reset during a velocity episode"
            full = obs["full_state"]
            q = full[:, 3:7]
            v_b = quat_apply_inverse(q, full[:, 7 + J : 10 + J])
            w_b = quat_apply_inverse(q, full[:, 10 + J : 13 + J])
            fell = (full[:, 2] < args.fall_height) | (-quat_apply_inverse(q, down)[:, 2] < cos_tilt)
            new = alive & fell
            fall_step[new] = t
            alive &= ~fell
            if t >= settle:
                m = alive.float()
                e_lin += m * (v_b[:, :2] - cmd[:, :2]).norm(dim=-1)
                e_yaw += m * (w_b[:, 2] - cmd[:, 2]).abs()
                v_sum += m[:, None] * torch.stack([v_b[:, 0], v_b[:, 1], w_b[:, 2]], -1)
                n += m
        ok = n > 0
        el, ey = e_lin[ok] / n[ok], e_yaw[ok] / n[ok]
        v_mean = v_sum[ok] / n[ok, None]
        zero = torch.arange(N, device=dev) < int(N * args.zero_frac)
        speed = cmd[:, :2].norm(dim=-1)

        def part(m):
            mk = m[ok]
            return dict(
                n=int(m.sum()),
                no_fall=float(alive[m].float().mean()),
                lin_err=float(el[mk].mean()) if mk.any() else None,
                yaw_err=float(ey[mk].mean()) if mk.any() else None,
            )

        res = dict(
            no_fall=float(alive.float().mean()),
            lin_err=float(el.mean()),
            yaw_err=float(ey.mean()),
            # error of the episode-mean velocity: removes the within-stride oscillation
            lin_err_mean_vel=float((v_mean[:, :2] - cmd[ok][:, :2]).norm(dim=-1).mean()),
            yaw_err_mean_vel=float((v_mean[:, 2] - cmd[ok][:, 2]).abs().mean()),
            mean_fall_seconds=float(fall_step[~alive].float().mean() * env.step_dt) if (~alive).any() else None,
            stand=part(zero),
            slow=part(~zero & (speed < 0.5)),
            fast=part(~zero & (speed >= 0.5)),
            eval_seconds=time.time() - t0,
        )
        return res

    out_dir = args.out or run
    os.makedirs(out_dir, exist_ok=True)
    if args.ckpts == "all":
        paths = sorted(glob.glob(os.path.join(run, "ckpt_*.pt")))
    elif args.ckpts == "last":
        paths = sorted(glob.glob(os.path.join(run, "ckpt_*.pt")))[-1:]
    else:
        paths = [os.path.join(run, p) for p in args.ckpts.split(",")]
    resf = os.path.join(out_dir, f"vel_{args.physics}{args.tag}.jsonl")
    for p in paths:
        ck = load(p)
        r = dict(
            ckpt=os.path.basename(p),
            updates=ck.get("updates"),
            train_seconds=ck.get("wall"),
            env_steps=ck.get("env_steps"),
            physics=args.physics,
            envs=N,
            seconds=args.seconds,
            ranges=dict(vx=args.vx, vy=args.vy, wz=args.wz),
            randomize=args.randomize,
            **evaluate(),
        )
        with open(resf, "a") as f:
            f.write(json.dumps(r) + "\n")
        print("VEL", json.dumps(r), flush=True)
    os._exit(0)
