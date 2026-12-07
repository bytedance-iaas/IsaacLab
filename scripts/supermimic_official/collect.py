# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Collect simulator transitions for offline world-model pretraining.

Each source is one policy checkpoint rolled in the simulator with the training randomization, optionally
with Gaussian noise added to its actions or with its actions replaced by Gaussian noise. One file per
source: state (N, T, 71), action (N, T, 29), sim_ctx (N, T, 33), done (N, T), in the layout of the
official replay buffer.

usage: python collect.py --physics newton --out data/x --num_envs 1024 --steps 400 \
           --sources name=ckpt.pt[:noise=0.2][:random=0.5] ...
"""

from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import base_parser, launch, motion_files  # noqa: E402

ap = base_parser()
ap.add_argument("--out", required=True)
ap.add_argument("--steps", type=int, default=400)
ap.add_argument("--sources", nargs="+", required=True)
args = ap.parse_args()

ctx, cfg = launch(args, randomize=True)
with ctx:
    import torch

    torch.manual_seed(args.seed)
    from il_env import G1TrackingEnv
    from supermimic.runners.supermimic_runner import SuperMimicRunnerCfg, build_actor, build_world_model
    from supermimic.tasks.task_spec import build_actor_obs_td

    cfg.motion_files = motion_files(args.motions)
    env = G1TrackingEnv(cfg)
    dev = env.device
    rcfg = SuperMimicRunnerCfg()
    wm = build_world_model(rcfg, env, dev)
    actor = build_actor(rcfg, wm, dev)
    actor.set_slot_mix({"motion": 1.0, "velocity": 0.0})
    rep, simctx = wm.representation, wm.sim_context
    specs = [ts for ts in actor.task_specs if ts.name == "motion"]
    os.makedirs(args.out, exist_ok=True)

    for src in args.sources:
        name, rest = src.split("=", 1)
        parts = rest.split(":")
        opts = dict(p.split("=") for p in parts[1:])
        noise, rand = float(opts.get("noise", 0)), float(opts.get("random", 0))
        path = os.path.join(args.out, name + ".pt")
        if os.path.exists(path):
            continue
        actor.load_state_dict(torch.load(parts[0], map_location=dev)["actor"])
        actor.eval()
        t0 = time.time()
        S, A, X, D = [], [], [], []
        with torch.inference_mode():
            obs, _ = env.reset()
            for _ in range(args.steps):
                full = obs["full_state"]
                aux = rep.extract_aux_state(full)
                goals = {ts.name: ts.extract_training_goal(env.motion, env.time_steps, aux) for ts in specs}
                a = actor(build_actor_obs_td(goals, rep.represent(full).unsqueeze(1)))
                if rand > 0:
                    a = rand * torch.randn_like(a)
                elif noise > 0:
                    a = a + noise * torch.randn_like(a)
                S.append(full.clone())
                A.append(a.clone())
                X.append(simctx.read(env).clone())
                obs, r, done, ex = env.step(a)
                D.append(done.bool().clone())
        data = dict(
            state=torch.stack(S, 1).cpu(),
            action=torch.stack(A, 1).cpu(),
            sim_ctx=torch.stack(X, 1).cpu(),
            done=torch.stack(D, 1).cpu(),
            source=src,
        )
        torch.save(data, path + ".part")
        os.replace(path + ".part", path)
        print(
            "COLLECT",
            name,
            f"done_rate={float(data['done'].float().mean()):.4f}",
            "seconds=%.0f" % (time.time() - t0),
            flush=True,
        )
    print("COLLECT_DONE", flush=True)
    os._exit(0)
