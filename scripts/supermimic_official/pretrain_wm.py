# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Pretrain the official world model offline on collected transitions, with no policy.

The world model, its learner (loss, horizon 8, 10 batches of 2048 windows per update, lr) and the replay
buffer sampling are the official ones; only the data source differs: files written by collect.py instead
of the transitions of the policy being trained. The simulator is started only because the official
``build_world_model`` reads the model sizes from the environment.

usage: python pretrain_wm.py --physics newton --out runs/x --data data/x [--updates 20000] [--init ckpt.pt]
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
ap.add_argument("--out", required=True)
ap.add_argument("--data", required=True, help="directory of collect.py files")
ap.add_argument("--only", default="", help="comma-separated substrings of source names to keep")
ap.add_argument("--updates", type=int, default=20000)
ap.add_argument("--ckpt_every", type=int, default=5000)
ap.add_argument("--init", default="", help="checkpoint whose world model (and input normalizers) is the start")
args = ap.parse_args()
args.num_envs = 64

ctx, cfg = launch(args, randomize=True)
with ctx:
    import torch

    torch.manual_seed(args.seed)
    from il_env import G1TrackingEnv
    from supermimic.learners.wm_learner import WorldModelLearner
    from supermimic.replay_buffer import FieldSpec, ReplayBuffer
    from supermimic.runners.supermimic_runner import SuperMimicRunnerCfg, build_world_model

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    cfg.motion_files = motion_files(args.motions)
    env = G1TrackingEnv(cfg)
    dev = env.device
    rcfg = SuperMimicRunnerCfg()
    wm = build_world_model(rcfg, env, dev)
    if args.init:
        wm.load_bundle(torch.load(args.init, map_location=dev)["world_model"])
    learner = WorldModelLearner(wm.dynamics, wm.representation, rcfg.wm, device=dev)

    files = [
        f
        for f in sorted(glob.glob(os.path.join(args.data, "*.pt")))
        if not args.only or any(k in os.path.basename(f) for k in args.only.split(","))
    ]
    parts = [torch.load(f) for f in files]
    E, T = sum(p["state"].shape[0] for p in parts), parts[0]["state"].shape[1]
    rb = ReplayBuffer(
        schema={
            "state": FieldSpec(parts[0]["state"].shape[-1]),
            "action": FieldSpec(parts[0]["action"].shape[-1]),
            "sim_ctx": FieldSpec(parts[0]["sim_ctx"].shape[-1]),
            "terminated": FieldSpec(dtype=torch.bool),
            "truncated": FieldSpec(dtype=torch.bool),
        },
        buffer_size=T,
        num_envs=E,
        device=dev,
    )
    for k, src in (("state", "state"), ("action", "action"), ("sim_ctx", "sim_ctx"), ("terminated", "done")):
        rb._storage[k][:] = torch.cat([p[src] for p in parts]).to(dev)
    rb.num_transitions = T
    del parts
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "args.json"), "w") as f:
        json.dump({"args": vars(args), "files": files, "envs": E, "steps": T, "transitions": E * T}, f, indent=1)
    print(f"[INFO] {len(files)} sources, {E} env rows x {T} steps = {E * T} transitions", flush=True)

    if not args.init:  # the input normalizers see the whole data set once, step by step as during collection
        for t in range(T):
            learner.update_normalization(rb._storage["state"][:, t], rb._storage["action"][:, t])

    def save(n):
        torch.save({"world_model": wm.bundle(), "updates": n}, os.path.join(args.out, f"ckpt_{n:06d}.pt"))

    log = open(os.path.join(args.out, "log.jsonl"), "a")  # noqa: SIM115
    t0 = time.time()
    for n in range(1, args.updates + 1):
        data = (rb.sample(rcfg.wm.horizon, rcfg.wm.batch_size) for _ in range(rcfg.wm.num_batches))
        logs = learner.update(data)
        if n % 100 == 0:
            row = {"updates": n, "seconds": time.time() - t0, **{k: float(v) for k, v in logs.items()}}
            log.write(json.dumps(row) + "\n")
            log.flush()
            if n % 1000 == 0:
                print("PRETRAIN", json.dumps(row), flush=True)
        if n % args.ckpt_every == 0 or n == args.updates:
            save(n)
    print("PRETRAIN_DONE", flush=True)
    os._exit(0)
