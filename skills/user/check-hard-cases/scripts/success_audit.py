# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""success_audit.py - does the success (or stage) function give credit for nothing?

--success MOD:FUNC names a callable f(env) -> bool tensor [num_envs] of the delivery (a method works too:
MOD:Class.method). It must only read the state; a function that counts its own calls cannot be audited this way.
Phase 1: --resets full env.reset() calls. Success is read right after each reset and after each of --steps zero-action
  env.step calls; one env-reset is one case. It must be false in all of them -> A_TRUE_AT_RESET (true with no action).
  An env that auto-resets inside those steps is excluded and counted, unless success was already true before (a
  success termination resets the env before it can be read again); all excluded -> not_checked.
Phase 2 (optional): --states MOD:FUNC names a generator g(env) of yours that yields (label, apply_fn, expected_bool).
  For each: env.reset(), apply_fn(env) writes the state (just outside each tolerance, a wrong place that also fits,
  still moving, ...), one physics step (scene write, sim step, scene update; not env.step, so a termination cannot
  reset the state first), then success must equal expected in every env -> A_WRONG_ON_STATE label=<label>.
  Without --states, phase 2 is listed as not checked and the result is decided by phase 1.

example:
  ./isaaclab.sh -p success_audit.py --deliv ~/deliv --gym Puzzle-v0 --cfg pkg.env_cfg:PuzzleEnvCfg --success pkg.mdp:task_success \\
      --states my_states:near_misses --out success.json
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _common as C

ap = C.parser(__doc__, "success_audit.json")
ap.add_argument("--success", default=None, help="MOD:FUNC, f(env) -> bool tensor [num_envs] (required)")
ap.add_argument("--resets", type=int, default=16, help="number of full env.reset() calls in phase 1 (default 16)")
ap.add_argument("--steps", type=int, default=3, help="zero-action env.step calls read after each reset (default 3)")
ap.add_argument("--states", default=None, help="MOD:FUNC, generator yielding (label, apply_fn(env), expected_bool)")


def check(env, args, R):
    import torch
    succ = C.load(args.success); N, dev = env.num_envs, env.device; ACT = C.zero_action(env)
    states = C.load(args.states) if args.states else None

    def read():
        s = torch.as_tensor(succ(env), device=dev).reshape(-1)
        if s.numel() != N:
            raise ValueError(f"--success returned {s.numel()} values for {N} envs")
        return s.bool()

    n = n_true = n_auto = 0; per_reset = []
    for r in range(args.resets):
        env.reset(); first = read().clone(); hit = first.clone(); auto = torch.zeros(N, dtype=torch.bool, device=dev)
        for _ in range(args.steps):
            auto |= C.env_step(env, ACT); hit |= read() & ~auto
        valid = ~auto | first; n += int(valid.sum()); n_true += int((hit & valid).sum()); n_auto += int((~valid).sum())
        per_reset.append(dict(true_right_after_reset=int(first.sum()), true_within_steps=int((hit & valid).sum()), auto_resets=int(auto.sum())))
        print(f"reset {r}: success true in {int((hit & valid).sum())}/{int(valid.sum())} env-resets (right after the reset {int(first.sum())});"
              f" auto-resets inside the steps {int(auto.sum())}", flush=True)
    R.details["phase1"] = dict(env_resets=n, true=n_true, excluded_auto_reset=n_auto, steps=args.steps, per_reset=per_reset)
    chk = "success false after reset with no action"
    if n == 0:
        R.row("not checked", chk, args.success, 0, 0, f"all {n_auto} env-resets auto-reset inside the steps")
    else:
        if n_true:
            R.finding("A_TRUE_AT_RESET", args.success, f"true_in_{n_true}_env_resets", "never_true_without_action", n_true, n)
        R.row("failed" if n_true else "passed", chk, args.success, n - n_true, n,
              f"true in {n_true} env-resets" if n_true else f"never true; 95 % upper bound on the rate {3.0 / n:.5f}", "", "A_TRUE_AT_RESET")

    if states is None:
        R.details["phase2"] = dict(checked=False, note="no --states given: constructed near-miss states were not checked")
        R.row("not checked", "success on constructed near-miss states", args.success, 0, 0, "no --states given")
    else:
        res = []
        for label, apply_fn, expected in states(env):
            env.reset(); apply_fn(env); C.physics_step(env, 1)
            s = read(); wrong = int((s != bool(expected)).sum()); res.append(dict(label=label, expected=bool(expected), true=int(s.sum()), wrong=wrong, n=N))
            print(f"state {label}: expected {bool(expected)}, success true in {int(s.sum())}/{N}", flush=True)
            if wrong:
                R.finding("A_WRONG_ON_STATE", args.success, f"true_in_{int(s.sum())}/{N}", f"expected_{bool(expected)}", wrong, N, label=label)
            R.row("failed" if wrong else "passed", f"success on constructed state '{label}' (expected {bool(expected)})", args.success, N - wrong, N,
                  f"true in {int(s.sum())}/{N}", "", "A_WRONG_ON_STATE")
        R.details["phase2"] = dict(checked=True, states=res)
        if not res:
            R.row("not checked", "success on constructed near-miss states", args.success, 0, 0, "--states yielded nothing")
    return R.result()


BASE = ["--cfg", "_selftest_scene:CleanCfg", "--resets", "4"]
SELFTEST = [
    ("true_at_reset", BASE + ["--success", "_selftest_scene:true_at_reset"],
     lambda d: "" if C.codes(d) == ["A_TRUE_AT_RESET"] and d["result"] == "fail" else f"a success that is true at reset should be caught, got {d['result']} {C.codes(d)}"),
    ("box_lifted_with_states", BASE + ["--success", "_selftest_scene:box_lifted", "--states", "_selftest_scene:states"],
     lambda d: "" if d["result"] == "pass" and not d["findings"] and d["details"]["phase2"]["checked"] and d["details"]["phase1"]["env_resets"] == 64
     else f"should pass with phase 2 checked, got {d['result']} {C.codes(d)}"),
    ("loose_tolerance_with_states", BASE + ["--success", "_selftest_scene:box_lifted_loose", "--states", "_selftest_scene:states"],
     lambda d: "" if C.codes(d) == ["A_WRONG_ON_STATE"] and d["result"] == "fail" else f"a too loose success should give A_WRONG_ON_STATE only, got {d['result']} {C.codes(d)}")]
C.main(ap, __file__, check, SELFTEST, required=("success",))
