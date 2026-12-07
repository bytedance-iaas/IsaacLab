# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Train the stock Isaac-Velocity-Flat-G1 task (Newton) with SuperMimic instead of PPO.

usage: python train_stock.py --out runs/x [--num_envs 4096] [--max_updates 5000] [--wm_init ckpt.pt]
"""

from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("SM_OFFICIAL_DIR", os.path.join(HERE, "..", "..", "supermimic_official")))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from stock_env import StockG1Env, StockTaskCfg, launch_stock  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--num_envs", type=int, default=4096)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--max_updates", type=int, default=5000)
ap.add_argument("--max_hours", type=float, default=0.0)
ap.add_argument("--ckpt_every", type=int, default=250)
ap.add_argument("--wm_init", default="")
ap.add_argument("--wm_freeze", action="store_true")
ap.add_argument("--reward_set", choices=["isaaclab", "paper"], default="isaaclab")
ap.add_argument("--reward_mult", default="", help="per-term multipliers, e.g. termination=0,feet_air=2")
ap.add_argument("--vx", default="", help="override the forward command range, e.g. -1.0,0.0 [m/s]")
ap.add_argument("--vy", default="", help="override the lateral command range [m/s]")
ap.add_argument("--wz", default="", help="override the yaw-rate command range [rad/s]")
ap.add_argument("--keep_push", action="store_true", help="keep the stock random pushes during training")
ctx, env_cfg, _, args = launch_stock(ap, sys.argv[1:])
with ctx:
    import gymnasium as gym
    import torch
    from flat_runner import FlatRunner
    from stock_env import TASK
    from supermimic.runners.supermimic_runner import SuperMimicRunnerCfg

    torch.manual_seed(args.seed)
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = args.seed
    ranges = env_cfg.commands.base_velocity.ranges
    for name, value in (("lin_vel_x", args.vx), ("lin_vel_y", args.vy), ("ang_vel_z", args.wz)):
        if value:
            setattr(ranges, name, tuple(float(x) for x in value.split(",")))
    if not args.keep_push:
        # a push is an external force outside the state; the world model cannot predict it
        env_cfg.events.push_robot = None
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    mult = {k: float(v) for k, v in (kv.split("=") for kv in args.reward_mult.split(",") if kv)}
    env = StockG1Env(gym.make(TASK, cfg=env_cfg).unwrapped, StockTaskCfg(reward_set=args.reward_set, reward_mult=mult))
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "args.json"), "w") as f:
        json.dump(
            {
                "args": {k: str(v) for k, v in vars(args).items()},
                "task": TASK,
                "fk_error_m": env.fk_error,
                "standing_root_height_m": env.task_cfg.reset_height,
                "gpu": torch.cuda.get_device_name(0),
            },
            f,
            indent=1,
        )
    runner = FlatRunner(
        env=env,
        cfg=SuperMimicRunnerCfg(),
        task_id=f"SuperMimic-{TASK}",
        device=str(env.device),
        out_dir=args.out,
        max_updates=args.max_updates,
        max_seconds=args.max_hours * 3600,
        ckpt_every_updates=args.ckpt_every,
        wm_init=args.wm_init or None,
        wm_freeze=args.wm_freeze,
    )
    runner.run()
    print("TRAIN_DONE", flush=True)
    os._exit(0)
