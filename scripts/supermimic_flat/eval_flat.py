# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Evaluate a flat velocity policy: one constant command per env for the whole episode.

Reported per checkpoint: share of envs that never fall, and the velocity errors after a settling time
(over steps before a fall), in total and per axis. Velocities are measured as the task defines the
command: planar velocity in the root's yaw frame, yaw rate in the world frame.

usage: python eval_flat.py --physics newton --run runs/x [--ckpts all] [--seconds 10]
"""

from __future__ import annotations

import glob
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("SM_OFFICIAL_DIR", os.path.join(HERE, "..", "supermimic_official")))
sys.path.insert(0, HERE)
from common import base_parser, launch, motion_files  # noqa: E402
from train_flat import flat_args, flat_cfg  # noqa: E402

ap = flat_args(base_parser())
ap.add_argument("--run", required=True)
ap.add_argument("--out", default="")
ap.add_argument("--ckpts", default="all")
ap.add_argument("--seconds", type=float, default=10.0)
ap.add_argument("--settle", type=float, default=1.0, help="seconds excluded from the velocity errors")
ap.add_argument("--vx", default="0,1.0")
ap.add_argument("--vy", default="-0.5,0.5")
ap.add_argument("--wz", default="-1.0,1.0")
ap.add_argument("--zero_frac", type=float, default=0.1, help="share of envs commanded to stand still")
ap.add_argument("--fall_height", type=float, default=0.45)
ap.add_argument("--fall_tilt_deg", type=float, default=60.0)
ap.add_argument("--randomize", action="store_true", help="keep the training randomization (default nominal)")
ap.add_argument("--tag", default="")
args = ap.parse_args()
run = args.run

overrides = dict(randomize=True) if args.randomize else dict(randomize=False, nominal_foot_friction=1.0)
ctx, track_cfg = launch(args, num_envs=args.num_envs, play=True, **overrides)
with ctx:
    import math

    import torch
    from flat_env import G1FlatEnv
    from flat_runner import build_flat_actor
    from supermimic.runners.supermimic_runner import SuperMimicRunnerCfg, build_world_model
    from supermimic.tasks.task_spec import build_actor_obs_td

    torch.manual_seed(args.seed)
    # no termination inside the env: a fall is judged here and the env is never reset mid-episode
    cfg = flat_cfg(track_cfg, args, fall_height=-1e9, fall_tilt=1e9, reset_vel_range=0.0)
    cfg.motion_files = motion_files(args.fk_clip)[:1]
    env = G1FlatEnv(cfg)
    dev, N = env.device, env.num_envs
    rcfg = SuperMimicRunnerCfg()
    wm = build_world_model(rcfg, env, dev)
    actor = build_flat_actor(rcfg, wm, dev)
    rep = wm.representation
    T = int(round(args.seconds / env.step_dt))
    settle = int(round(args.settle / env.step_dt))

    def rng(s):
        return tuple(float(x) for x in s.split(","))

    g = torch.Generator(device="cpu").manual_seed(args.seed)
    lo = torch.tensor([rng(args.vx)[0], rng(args.vy)[0], rng(args.wz)[0]])
    hi = torch.tensor([rng(args.vx)[1], rng(args.vy)[1], rng(args.wz)[1]])
    cmd = lo + torch.rand(N, 3, generator=g) * (hi - lo)
    cmd[: int(N * args.zero_frac)] = 0.0
    cmd = cmd.to(dev)
    cos_tilt = math.cos(math.radians(args.fall_tilt_deg))

    def load(path):
        ck = torch.load(path, map_location=dev)
        wm.load_bundle(ck["world_model"])
        actor.load_state_dict(ck["actor"])
        actor.eval()
        return ck

    @torch.inference_mode()
    def evaluate():
        obs, _ = env.reset()
        env.set_commands(cmd)
        alive = torch.ones(N, dtype=torch.bool, device=dev)
        fall_step = torch.full((N,), T, device=dev)
        err = torch.zeros(N, 3, device=dev)  # |vx|, |vy|, |wz| errors
        e_lin = torch.zeros(N, device=dev)
        v_sum = torch.zeros(N, 3, device=dev)
        n = torch.zeros(N, device=dev)
        path = torch.zeros(N, device=dev)  # distance travelled by the root, from positions only [m]
        t0 = time.time()
        for t in range(T):
            full = obs["full_state"]
            xy_before = full[:, :2].clone()
            td = build_actor_obs_td({"velocity": cmd}, rep.represent(full).unsqueeze(1))
            obs, _, done, _ = env.step(actor(td))
            assert not done.any(), "env reset during an evaluation episode"
            full = obs["full_state"]
            r = rep.represent(full)
            m = env.task.measured(full[:, :7], r)
            fell = (r[:, 0] < args.fall_height) | (-r[:, 3] < cos_tilt)
            fall_step[alive & fell] = t
            alive &= ~fell
            if t >= settle:
                a = alive.float()
                err += a[:, None] * (m - cmd).abs()
                e_lin += a * (m[:, :2] - cmd[:, :2]).norm(dim=-1)
                v_sum += a[:, None] * m
                path += a * (full[:, :2] - xy_before).norm(dim=-1)
                n += a
        ok = n > 0
        nn_ = n[ok, None]
        e, el, v_mean = err[ok] / nn_, e_lin[ok] / n[ok], v_sum[ok] / nn_
        bias = v_mean - cmd[ok]
        zero = torch.arange(N, device=dev) < int(N * args.zero_frac)
        speed = cmd[:, :2].norm(dim=-1)

        def part(mask):
            mk = mask[ok]
            return dict(
                n=int(mask.sum()),
                no_fall=float(alive[mask].float().mean()),
                lin_err=float(el[mk].mean()) if mk.any() else None,
                yaw_err=float(e[mk, 2].mean()) if mk.any() else None,
            )

        # independent check of the speed: distance travelled / time against the commanded planar speed
        path_speed = path[ok] / (n[ok] * env.step_dt)
        return dict(
            path_speed=float(path_speed.mean()),
            cmd_speed=float(speed[ok].mean()),
            path_speed_err=float((path_speed - speed[ok]).abs().mean()),
            no_fall=float(alive.float().mean()),
            lin_err=float(el.mean()),
            yaw_err=float(e[:, 2].mean()),
            vx_err=float(e[:, 0].mean()),
            vy_err=float(e[:, 1].mean()),
            # error of the episode-mean velocity: removes the within-stride oscillation
            lin_err_mean_vel=float(bias[:, :2].norm(dim=-1).mean()),
            yaw_err_mean_vel=float(bias[:, 2].abs().mean()),
            bias=dict(vx=float(bias[:, 0].mean()), vy=float(bias[:, 1].mean()), wz=float(bias[:, 2].mean())),
            mean_fall_seconds=float(fall_step[~alive].float().mean() * env.step_dt) if (~alive).any() else None,
            stand=part(zero),
            slow=part(~zero & (speed < 0.5)),
            fast=part(~zero & (speed >= 0.5)),
            eval_seconds=time.time() - t0,
        )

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
        res = dict(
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
            f.write(json.dumps(res) + "\n")
        print("VEL", json.dumps(res), flush=True)
    os._exit(0)
