# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Train official SuperMimic (SuperMimic-GenCoord-G1 defaults) on Isaac Lab 3.0, PhysX or Newton.

Mirrors HybridRobotics/supermimic src/supermimic/scripts/train.py: build the env, build
``SuperMimicRunner(env, SuperMimicRunnerCfg())`` and ``run()``. Only the env construction and
the stop/checkpoint arguments differ.

usage: python train.py --physics physx --out runs/x [--num_envs 4096] [--max_updates 20000]
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import base_parser, launch, motion_files  # noqa: E402

ap = base_parser()
ap.add_argument("--out", required=True)
ap.add_argument("--max_updates", type=int, default=20000, help="world-model + policy updates (official iterations)")
ap.add_argument("--max_hours", type=float, default=0.0)
ap.add_argument("--ckpt_every", type=int, default=1000, help="numbered checkpoint every this many updates")
ap.add_argument("--buffer_size", type=int, default=0, help="0 keeps the official 1000 steps per env")
ap.add_argument("--wm_batch", type=int, default=0, help="0 keeps the official 2048")
ap.add_argument("--policy_batch", type=int, default=0, help="0 keeps the official 4096")
ap.add_argument(
    "--velocity_frac",
    type=float,
    default=0.0,
    help="share of envs driven through the official velocity-command channel (official default 0)",
)
ap.add_argument("--wm_init", default="", help="checkpoint whose world model is loaded before training")
ap.add_argument(
    "--wm_freeze", action="store_true", help="with --wm_init: never update the world model or its normalizers"
)
args = ap.parse_args()

ctx, cfg = launch(args)
with ctx:
    import torch

    torch.manual_seed(args.seed)
    from il_env import G1TrackingEnv
    from supermimic.runners.supermimic_runner import SuperMimicRunner, SuperMimicRunnerCfg

    cfg.motion_files = motion_files(args.motions, check=not args.skip_motion_check)
    runner_cfg = SuperMimicRunnerCfg()
    # official train.py: runner sampling_mode "return" drives the command's "external" mode
    cfg.sampling_mode = "external" if runner_cfg.sampling_mode == "return" else runner_cfg.sampling_mode
    if args.velocity_frac > 0:
        runner_cfg.slot_mix = {"motion": 1.0 - args.velocity_frac, "velocity": args.velocity_frac}
    if args.buffer_size:
        runner_cfg.buffer_size = args.buffer_size
    if args.wm_batch:
        runner_cfg.wm.batch_size = args.wm_batch
    if args.policy_batch:
        runner_cfg.policy.batch_size = args.policy_batch
    # official configure_torch_backends(): TF32 on
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    env = G1TrackingEnv(cfg)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "args.json"), "w") as f:
        json.dump(
            {
                "args": vars(args),
                "env": {k: str(v) for k, v in vars(cfg).items()},
                "frames": env.motion.time_step_total,
                "clips": env.motion.motion_names,
                "gpu": torch.cuda.get_device_name(0),
            },
            f,
            indent=1,
        )
    runner = SuperMimicRunner(
        env=env,
        cfg=runner_cfg,
        task_id=f"SuperMimic-GenCoord-G1-isaaclab-{args.physics}",
        device=args.device,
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
