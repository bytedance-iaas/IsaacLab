# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Train a G1 flat-ground velocity policy with SuperMimic (world model + policy optimized through it).

usage: python train_flat.py --physics newton --out runs/x [--wm_init ckpt.pt] [--reward_set isaaclab|paper]
"""

from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("SM_OFFICIAL_DIR", os.path.join(HERE, "..", "supermimic_official")))
sys.path.insert(0, HERE)
from common import base_parser, launch, motion_files  # noqa: E402


def flat_args(ap):
    ap.add_argument("--reward_set", choices=["isaaclab", "paper"], default="isaaclab")
    ap.add_argument("--reward_mult", default="", help="per-term multipliers, e.g. termination=0,feet_air=2")
    ap.add_argument("--fk_clip", default="walk1_subject1", help="any one clip; only its kinematic tree is used")
    return ap


def flat_cfg(track_cfg, args, **overrides):
    """``FlatCfg`` carrying the robot settings of ``track_cfg``."""
    from flat_cfg import FlatCfg

    base = {k: v for k, v in vars(track_cfg).items() if k != "episode_length_s"}
    mult = {k: float(v) for k, v in (kv.split("=") for kv in args.reward_mult.split(",") if kv)}
    cfg = FlatCfg(**base, reward_set=args.reward_set, reward_mult=mult)
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


if __name__ == "__main__":
    ap = flat_args(base_parser())
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_updates", type=int, default=10000)
    ap.add_argument("--max_hours", type=float, default=0.0)
    ap.add_argument("--ckpt_every", type=int, default=1000)
    ap.add_argument("--wm_init", default="", help="checkpoint whose world model is loaded before training")
    ap.add_argument("--wm_freeze", action="store_true")
    args = ap.parse_args()

    ctx, track_cfg = launch(args)
    with ctx:
        import torch

        torch.manual_seed(args.seed)
        from flat_env import G1FlatEnv
        from flat_runner import FlatRunner
        from supermimic.runners.supermimic_runner import SuperMimicRunnerCfg

        cfg = flat_cfg(track_cfg, args)
        cfg.motion_files = motion_files(args.fk_clip)[:1]
        runner_cfg = SuperMimicRunnerCfg()
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        env = G1FlatEnv(cfg)
        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, "args.json"), "w") as f:
            json.dump(
                {
                    "args": vars(args),
                    "env": {k: str(v) for k, v in vars(cfg).items()},
                    "gpu": torch.cuda.get_device_name(0),
                },
                f,
                indent=1,
            )
        runner = FlatRunner(
            env=env,
            cfg=runner_cfg,
            task_id=f"SuperMimic-Flat-G1-isaaclab-{args.physics}",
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
