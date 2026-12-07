# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Evaluate policies of the stock Isaac-Velocity-Flat-G1 task with one protocol for SuperMimic and PPO.

Every env gets one constant command for the whole episode, starts from the stock reset pose at rest,
and is never reset (the torso-contact termination is off; a fall is judged here from the root height
and tilt). Nominal conditions: no observation noise, no pushes, no mass randomization.

Reported per checkpoint: share of envs that never fall and the velocity errors after a settling time,
with the velocity measured as the task defines the command (planar velocity in the root's yaw frame,
world yaw rate). ``path_speed`` is an independent check from root positions only.

usage: python eval_stock.py --kind sm  --run runs/x          (SuperMimic checkpoints ckpt_*.pt)
       python eval_stock.py --kind ppo --run logs/.../<run>  (rsl_rl checkpoints model_*.pt)
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("SM_OFFICIAL_DIR", os.path.join(HERE, "..", "..", "supermimic_official")))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from stock_env import StockG1Env, StockTaskCfg, launch_stock  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--kind", choices=["sm", "ppo"], required=True)
ap.add_argument("--run", required=True)
ap.add_argument("--out", default="")
ap.add_argument("--ckpts", default="all", help="all | last | every:<n> | comma list of file names")
ap.add_argument("--num_envs", type=int, default=512)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--seconds", type=float, default=10.0)
ap.add_argument("--settle", type=float, default=1.0)
ap.add_argument("--vx", default="0,1.0")
ap.add_argument("--vy", default="-0.5,0.5")
ap.add_argument("--wz", default="-1.0,1.0")
ap.add_argument("--zero_frac", type=float, default=0.1)
ap.add_argument("--fall_height", type=float, default=0.4)
ap.add_argument("--fall_tilt_deg", type=float, default=60.0)
ap.add_argument("--tag", default="")
ctx, env_cfg, agent_cfg, args = launch_stock(ap, sys.argv[1:])
with ctx:
    import gymnasium as gym
    import torch
    from flat_task import FlatTask
    from stock_env import TASK
    from supermimic.utils.gencoord_helpers import compute_gencoord_state

    torch.manual_seed(args.seed)
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = args.seed
    env_cfg.episode_length_s = 1.0e4
    env_cfg.observations.policy.enable_corruption = False
    env_cfg.terminations.base_contact = None
    env_cfg.events.push_robot = None
    env_cfg.events.add_base_mass = None
    env_cfg.events.reset_base.params["velocity_range"] = {}
    cmd_cfg = env_cfg.commands.base_velocity
    cmd_cfg.heading_command = False
    cmd_cfg.rel_standing_envs = 0.0
    cmd_cfg.resampling_time_range = (1.0e9, 1.0e9)
    raw = gym.make(TASK, cfg=env_cfg)
    env = StockG1Env(raw.unwrapped, StockTaskCfg())
    dev, N = env.device, env.num_envs
    T, settle = int(round(args.seconds / env.step_dt)), int(round(args.settle / env.step_dt))

    def rng(s):
        return tuple(float(x) for x in s.split(","))

    g = torch.Generator(device="cpu").manual_seed(args.seed)
    lo = torch.tensor([rng(args.vx)[0], rng(args.vy)[0], rng(args.wz)[0]])
    hi = torch.tensor([rng(args.vx)[1], rng(args.vy)[1], rng(args.wz)[1]])
    cmd = lo + torch.rand(N, 3, generator=g) * (hi - lo)
    cmd[: int(N * args.zero_frac)] = 0.0
    cmd = cmd.to(dev)
    cos_tilt = math.cos(math.radians(args.fall_tilt_deg))

    if args.kind == "sm":
        from flat_runner import build_flat_actor
        from supermimic.runners.supermimic_runner import SuperMimicRunnerCfg, build_world_model
        from supermimic.tasks.task_spec import build_actor_obs_td

        rcfg = SuperMimicRunnerCfg()
        wm = build_world_model(rcfg, env, dev)
        actor = build_flat_actor(rcfg, wm, dev)
        pattern, key = "ckpt_*.pt", "updates"

        def load(path):
            ck = torch.load(path, map_location=dev)
            wm.load_bundle(ck["world_model"])
            actor.load_state_dict(ck["actor"])
            actor.eval()
            return dict(updates=ck.get("updates"), train_seconds=ck.get("wall"), env_steps=ck.get("env_steps"))

        def act(_):
            full = env.get_observations()["full_state"]
            return actor(build_actor_obs_td({"velocity": cmd}, wm.representation.represent(full).unsqueeze(1)))
    else:
        from importlib import metadata

        from rsl_rl.runners import OnPolicyRunner

        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg

        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, metadata.version("rsl-rl-lib"))
        wrapped = RslRlVecEnvWrapper(raw, clip_actions=agent_cfg.clip_actions)
        ppo = OnPolicyRunner(wrapped, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        pattern, key = "model_*.pt", "iteration"
        policy = [None]

        def load(path):
            ppo.load(path)
            policy[0] = ppo.get_inference_policy(device=dev)
            return dict(iteration=int(re.search(r"model_(\d+)", path).group(1)))

        def act(_):
            # the policy observation is recomputed so that it carries the fixed command
            actions = policy[0](wrapped.get_observations())
            clip = agent_cfg.clip_actions
            return actions if clip is None else actions.clamp(-clip, clip)

    @torch.inference_mode()
    def evaluate():
        env.reset()
        env.set_commands(cmd)
        # the cached policy observation still carries the command drawn at reset
        raw.unwrapped.obs_buf = raw.unwrapped.observation_manager.compute()
        alive = torch.ones(N, dtype=torch.bool, device=dev)
        fall_step = torch.full((N,), T, device=dev)
        err, v_sum = torch.zeros(N, 3, device=dev), torch.zeros(N, 3, device=dev)
        e_lin, n, path = (torch.zeros(N, device=dev) for _ in range(3))
        t0 = time.time()
        for t in range(T):
            xy_before = env.full_state()[:, :2].clone()
            obs, _, done, _ = env.step(act(t))
            assert not done.any(), "env reset during an evaluation episode"
            env.set_commands(cmd)
            full = obs["full_state"]
            r = compute_gencoord_state(full)
            m = FlatTask.measured(full[:, :7], r)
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
        e, el, bias = err[ok] / nn_, e_lin[ok] / n[ok], v_sum[ok] / nn_ - cmd[ok]
        zero = torch.arange(N, device=dev) < int(N * args.zero_frac)
        speed = cmd[:, :2].norm(dim=-1)
        path_speed = path[ok] / (n[ok] * env.step_dt)

        def part(mask):
            mk = mask[ok]
            return dict(
                n=int(mask.sum()),
                no_fall=float(alive[mask].float().mean()),
                lin_err=float(el[mk].mean()) if mk.any() else None,
                yaw_err=float(e[mk, 2].mean()) if mk.any() else None,
            )

        return dict(
            no_fall=float(alive.float().mean()),
            lin_err=float(el.mean()),
            yaw_err=float(e[:, 2].mean()),
            vx_err=float(e[:, 0].mean()),
            vy_err=float(e[:, 1].mean()),
            lin_err_mean_vel=float(bias[:, :2].norm(dim=-1).mean()),
            yaw_err_mean_vel=float(bias[:, 2].abs().mean()),
            path_speed=float(path_speed.mean()),
            cmd_speed=float(speed[ok].mean()),
            mean_fall_seconds=float(fall_step[~alive].float().mean() * env.step_dt) if (~alive).any() else None,
            stand=part(zero),
            slow=part(~zero & (speed < 0.5)),
            fast=part(~zero & (speed >= 0.5)),
            eval_seconds=time.time() - t0,
        )

    def number(p):
        return int(re.search(r"_(\d+)\.pt$", p).group(1))

    paths = sorted(glob.glob(os.path.join(args.run, pattern)), key=number)
    if args.ckpts == "last":
        paths = paths[-1:]
    elif args.ckpts.startswith("every:"):
        k = int(args.ckpts.split(":")[1])
        paths = [p for p in paths if number(p) % k == 0 or p == paths[-1]]
    elif args.ckpts != "all":
        paths = [os.path.join(args.run, p) for p in args.ckpts.split(",")]
    out_dir = args.out or args.run
    os.makedirs(out_dir, exist_ok=True)
    resf = os.path.join(out_dir, f"vel_stock_{args.kind}{args.tag}.jsonl")
    for p in paths:
        res = dict(
            ckpt=os.path.basename(p),
            kind=args.kind,
            mtime=os.path.getmtime(p),
            envs=N,
            seconds=args.seconds,
            **load(p),
            **evaluate(),
        )
        with open(resf, "a") as f:
            f.write(json.dumps(res) + "\n")
        print("VEL", json.dumps(res), flush=True)
    os._exit(0)
