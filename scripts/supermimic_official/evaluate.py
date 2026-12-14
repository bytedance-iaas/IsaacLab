# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Evaluate checkpoints of the Isaac Lab port, and measure world-model rollout errors.

Tracking score (the paper's / our earlier reports' measure): every clip played once from its first
frame with the deterministic actor, no randomization (foot friction 1.0, nominal CoM, no encoder
bias), no reset noise; a clip fails when a training termination fires. Score of a clip = summed env
reward over the clip / (clip steps x maximum step reward); the score is the mean over clips.

World-model errors (--wm): the policy runs in the simulator with the training randomization; the
world model is rolled open loop on the logged actions from logged states, and its root position /
height and tracked-body positions are compared with the simulator at 1, 8, 32 and 65 steps (1.3 s).

usage: python evaluate.py --physics physx --run runs/x [--ckpts all|last|ckpt_010000.pt,...] [--wm]
"""

from __future__ import annotations

import glob
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import base_parser, launch, motion_files  # noqa: E402

ap = base_parser()
ap.add_argument("--run", required=True)
ap.add_argument("--out", default="")
ap.add_argument("--ckpts", default="all")
ap.add_argument("--reps", type=int, default=2, help="envs per clip")
ap.add_argument("--wm", action="store_true", help="also measure world-model open-loop errors (last checkpoint)")
ap.add_argument(
    "--policy_ckpt", default="", help="wm mode: checkpoint file in --run that provides the policy (default last)"
)
ap.add_argument(
    "--wm_ckpt", default="", help="wm mode: checkpoint path that provides the world model (default the policy's)"
)
ap.add_argument(
    "--act_noise", type=float, default=0.0, help="wm mode: std of Gaussian noise added to the policy action"
)
ap.add_argument(
    "--act_random", type=float, default=0.0, help="wm mode: replace the policy action by Gaussian noise of this std"
)
ap.add_argument(
    "--wm_full_windows",
    action="store_true",
    help="wm mode: only score windows with no reset in all 65 steps (the earlier behaviour)",
)
ap.add_argument("--tag", default="", help="wm mode: suffix of the result file")
args = ap.parse_args()
run = args.run

wm_mode = args.wm and args.ckpts == "wmonly"
overrides = (
    dict(randomize=True)
    if wm_mode
    else dict(randomize=False, nominal_foot_friction=1.0, play=True, sampling_mode="start")
)
ctx, cfg = launch(args, num_envs=1024 if wm_mode else 40 * args.reps, **overrides)
with ctx:
    import torch
    from il_env import G1TrackingEnv
    from supermimic.runners.supermimic_runner import SuperMimicRunnerCfg, build_actor, build_world_model
    from supermimic.tasks.task_spec import build_actor_obs_td

    cfg.motion_files = motion_files(args.motions, check=not args.skip_motion_check)
    if not wm_mode:
        cfg.pose_range, cfg.velocity_range, cfg.joint_position_range = {}, {}, (0.0, 0.0)
    env = G1TrackingEnv(cfg)
    dev, N = env.device, env.num_envs
    rcfg = SuperMimicRunnerCfg()
    wm = build_world_model(rcfg, env, dev)
    actor = build_actor(rcfg, wm, dev)
    actor.set_slot_mix({"motion": 1.0, "velocity": 0.0})
    rep, simctx = wm.representation, wm.sim_context
    specs = [ts for ts in actor.task_specs if ts.name == "motion"]

    def load(path):
        ck = torch.load(path, map_location=dev)
        wm.load_bundle(ck["world_model"])
        actor.load_state_dict(ck["actor"])
        actor.eval()
        wm.dynamics.eval()
        return ck

    @torch.inference_mode()
    def act(obs):
        full = obs["full_state"]
        r = rep.represent(full)
        aux = rep.extract_aux_state(full)
        goals = {ts.name: ts.extract_training_goal(env.motion, env.time_steps, aux) for ts in specs}
        td = build_actor_obs_td(goals, r.unsqueeze(1))
        return actor(td), full, r, aux

    ends = env.motion.motion_ends
    starts = torch.cat([ends.new_zeros(1), ends[:-1]])
    C = len(ends)
    names = env.motion.motion_names
    max_step = env.step_dt * sum(w for w, _ in cfg.rewards.values() if w > 0)

    @torch.inference_mode()
    def eval_tracking():
        clip = torch.arange(N, device=dev) % C
        obs, _ = env.reset(forced_frames=starts[clip])
        alive = torch.ones(N, dtype=torch.bool, device=dev)
        ok = torch.zeros(N, dtype=torch.bool, device=dev)
        rsum = torch.zeros(N, device=dev)
        steps = torch.zeros(N, device=dev)
        n_full = (ends - starts - 1)[clip].float()
        t0 = time.time()
        while alive.any():
            a, *_ = act(obs)
            obs, r, done, ex = env.step(a)
            rsum += r * alive
            steps += alive
            tout = ex["time_outs"]
            ok |= alive & tout
            alive &= done == 0
        per = {}
        for c in range(C):
            m = clip == c
            per[names[c]] = dict(
                success=float(ok[m].float().mean()),
                score=float((rsum[m] / (n_full[m] * max_step)).mean()),
                len_frac=float((steps[m] / n_full[m]).mean()),
            )
        return dict(
            score=sum(v["score"] for v in per.values()) / C,
            success=sum(v["success"] for v in per.values()) / C,
            clips_failing=sum(v["success"] < 0.5 for v in per.values()),
            clips=C,
            eval_seconds=time.time() - t0,
            per_clip=per,
        )

    @torch.inference_mode()
    def eval_wm(steps_total=400, horizons=(1, 8, 32, 65)):
        obs, _ = env.reset()
        S, A, P, X, D, F = [], [], [], [], [], []
        for _ in range(steps_total):
            a, full, _, _ = act(obs)
            if args.act_random > 0:
                a = args.act_random * torch.randn_like(a)
            elif args.act_noise > 0:
                a = a + args.act_noise * torch.randn_like(a)
            F.append(env.time_steps.clone())
            S.append(full.clone())
            A.append(a.clone())
            P.append(env.action.clone())
            X.append(simctx.read(env).clone())
            obs, r, done, ex = env.step(a)
            D.append(done.bool().clone())
        S, A, X, D, F = torch.stack(S), torch.stack(A), torch.stack(X), torch.stack(D), torch.stack(F)
        cats = sorted({re.match(r"[A-Za-z]+", n).group(0) for n in names})
        clip_cat = torch.tensor([cats.index(re.match(r"[A-Za-z]+", n).group(0)) for n in names], device=dev)
        Cat = clip_cat[
            torch.bucketize(F, ends, right=True).clamp(max=C - 1)
        ]  # motion category of each env at each step
        H = max(horizons)
        out, t0s = {}, list(range(50, steps_total - H - 1, 25))
        acc = {
            h: {"root_pos_mm": [], "root_z_mm": [], "body_pos_mm": [], "root_rot_rad": [], "cat": []} for h in horizons
        }
        final_z = []
        from supermimic.vendor.lab_math import quat_error_magnitude

        for t0 in t0s:
            okm = ~D[t0 : t0 + (H if args.wm_full_windows else 1)].any(0)  # windows without a reset
            if not okm.any():
                continue
            live = torch.ones(int(okm.sum()), dtype=torch.bool, device=dev)
            s0 = S[t0][okm]
            aux, r = rep.extract_aux_state(s0), rep.represent(s0)
            ctx_ = X[t0][okm]
            for k in range(H):
                aux, r = wm.dynamics(r, A[t0 + k][okm], aux, ctx_)
                live &= ~D[t0 + k][okm]  # the simulator reset during this step: later frames are another episode
                h = k + 1
                if h in acc and live.any():
                    tru = S[t0 + h][okm][live]
                    aux_all, r_all, aux, r = aux, r, aux[live], r[live]
                    acc[h]["cat"].append(Cat[t0][okm][live])
                    acc[h]["root_pos_mm"].append(1000 * (aux[:, :3] - tru[:, :3]).norm(dim=-1))
                    acc[h]["root_z_mm"].append(1000 * (aux[:, 2] - tru[:, 2]).abs())
                    acc[h]["root_rot_rad"].append(quat_error_magnitude(aux[:, 3:7], tru[:, 3:7]))
                    pb = env.motion.fk(
                        *rep.reconstruct_full_state(aux, r).split([3, 4, 29, 3, 3, 29], -1)[:3],
                        torch.zeros_like(aux[:, :3]),
                        torch.zeros_like(aux[:, :3]),
                        torch.zeros_like(r[:, :29]),
                    )[0]
                    pt = env.motion.fk(
                        tru[:, :3],
                        tru[:, 3:7],
                        tru[:, 7:36],
                        torch.zeros_like(aux[:, :3]),
                        torch.zeros_like(aux[:, :3]),
                        torch.zeros_like(r[:, :29]),
                    )[0]
                    acc[h]["body_pos_mm"].append(1000 * (pb - pt).norm(dim=-1).mean(-1))
                    if h == H:
                        final_z.append(torch.stack([aux[:, 2], tru[:, 2]], -1))
                    aux, r = aux_all, r_all
        by_cat = {c: {} for c in cats}
        for h, d in acc.items():
            cat_h = torch.cat(d.pop("cat")) if d["cat"] else None
            out[h] = {
                k: dict(
                    mean=float(torch.cat(v).mean()),
                    median=float(torch.cat(v).median()),
                    p90=float(torch.cat(v).quantile(0.9)),
                    n=int(torch.cat(v).numel()),
                )
                for k, v in d.items()
                if v
            }
            for ci, c in enumerate(cats):
                if cat_h is None or not (cat_h == ci).any():
                    continue
                by_cat[c][h] = {k: float(torch.cat(v)[cat_h == ci].mean()) for k, v in d.items() if v}
                by_cat[c][h]["n"] = int((cat_h == ci).sum())
        out["by_category"] = by_cat
        if not final_z:
            return out
        z = torch.cat(final_z)
        out["height_at_1.3s"] = dict(
            pred_min=float(z[:, 0].min()),
            pred_max=float(z[:, 0].max()),
            true_min=float(z[:, 1].min()),
            true_max=float(z[:, 1].max()),
            frac_abs_err_gt_0p1m=float(((z[:, 0] - z[:, 1]).abs() > 0.1).float().mean()),
            n=int(z.shape[0]),
        )
        return out

    out_dir = args.out or run
    os.makedirs(out_dir, exist_ok=True)
    if wm_mode:
        last = (
            os.path.join(run, args.policy_ckpt)
            if args.policy_ckpt
            else sorted(glob.glob(os.path.join(run, "ckpt_*.pt")))[-1]
        )
        load(last)
        if args.wm_ckpt:
            wm.load_bundle(torch.load(args.wm_ckpt, map_location=dev)["world_model"])
            wm.dynamics.eval()
        res = dict(
            ckpt=os.path.basename(last),
            policy=last,
            wm_ckpt=args.wm_ckpt or last,
            act_noise=args.act_noise,
            act_random=args.act_random,
            physics=args.physics,
            wm=eval_wm(),
        )
        with open(os.path.join(out_dir, f"wm_err_{args.physics}{args.tag}.json"), "w") as f:
            json.dump(res, f, indent=1)
        print("WM", json.dumps(res), flush=True)
    else:
        if args.ckpts == "all":
            paths = sorted(glob.glob(os.path.join(run, "ckpt_*.pt")))
        elif args.ckpts == "last":
            paths = sorted(glob.glob(os.path.join(run, "ckpt_*.pt")))[-1:]
        else:
            paths = [os.path.join(run, p) for p in args.ckpts.split(",")]
        resf = os.path.join(out_dir, f"eval_{args.physics}.jsonl")
        done_names = set()
        if os.path.exists(resf):
            with open(resf) as f:
                done_names = {json.loads(line)["ckpt"] for line in f}
        for p in paths:
            if os.path.basename(p) in done_names:
                continue
            ck = load(p)
            r = eval_tracking()
            r = dict(
                ckpt=os.path.basename(p),
                updates=ck.get("updates"),
                train_seconds=ck.get("wall"),
                env_steps=ck.get("env_steps"),
                physics=args.physics,
                **r,
            )
            with open(resf, "a") as f:
                f.write(json.dumps(r) + "\n")
            print("EVAL", json.dumps({k: v for k, v in r.items() if k != "per_clip"}), flush=True)
    os._exit(0)
