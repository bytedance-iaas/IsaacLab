# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""calibrate_force.py - can a force, hold or stillness number measured in this scene be trusted?

For each object in --objects (one at a time; every env is one case): env.reset(), settle --settle s, keep the envs
where the object is at rest (moved < 0.2 mm over the last 0.25 s of the settle; the others are counted as excluded;
before (ii) and (iii) the object is put back and must be at rest again, or the case is left out of that test), then
  (i)   lift it 1 mm by writing its pose with zero velocity: it must fall back (below +0.5 mm) within 0.1 s
        -> C_ASLEEP  (the body does not respond: asleep, kinematic or frozen; zero motion read on it proves nothing)
  (ii)  upward force 0.98 x weight at the centre of mass for --t s: it must not rise more than --tol_mm
        -> C_LIFTS_BELOW_WEIGHT  (a setting takes weight away: stabilization, gravity off, ...)
  (iii) upward force 1.02 x weight for --t s: the rise must be 0.02 g t^2 / 2 within +-rel_tol (relative)
        -> C_NOT_FREE_BODY  (damping, a velocity limit or a constraint keeps a free body from moving like one)
Weight = mass read from the simulator x gravity from the sim cfg. The physics is stepped directly (scene write, sim
step, scene update), so no action, termination or auto-reset interrupts the test.
Use it on objects that rest freely on a support: on a table, not inside a tight fit, nothing lying on them (a part under
another part is held down and reads as C_NOT_FREE_BODY). A setting that takes weight away shows in every case of an
object; a few cases of a sub-millimetre rise on an object that also moves after resets usually mean that it
rolled or tipped on its support once nearly all its weight was taken off: read the cases k/n before the code.
While a finding stands, a press / pull / push / hold / stillness number from this scene measures the setting, not the scene.

example:
  ./isaaclab.sh -p calibrate_force.py --deliv ~/deliv --gym My-Task-v0 --cfg my_pkg.env_cfg:MyEnvCfg --objects mug,sugar_box --out calib.json
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _common as C

ap = C.parser(__doc__, "calibrate_force.json")
ap.add_argument("--objects", default="", help="comma-separated scene names of the rigid objects to calibrate (required)")
ap.add_argument("--t", type=float, default=0.5, help="duration of each force [s] (default 0.5)")
ap.add_argument("--tol_mm", type=float, default=0.1, help="largest allowed rise under 0.98 x weight [mm] (default 0.1)")
ap.add_argument("--rel_tol", type=float, default=0.25, help="allowed relative error of the rise under 1.02 x weight (default 0.25)")
ap.add_argument("--settle", type=float, default=0.5, help="settle time after each reset [s] (default 0.5)")


def check(env, args, R):
    import torch
    N, dev, g = env.num_envs, env.device, C.gravity(env)
    nt = C.ticks(env, args.t); expected = 0.02 * g * (nt * env.physics_dt) ** 2 / 2
    R.details.update(gravity=g, t=args.t, expected_rise_102_mm=expected * 1e3)
    for name in C.names(env, args.objects):
        env.reset()
        m = C.masses(env, name); W = (m * g)[:, None] * C.T(env, [0.0, 0.0, 1.0])
        z = lambda: C.pose(env, name)[0][:, 2].clone()

        def still():  # at rest right now: moved < 0.2 mm over 0.1 s
            a = C.pose(env, name)[0]; C.physics_step(env, C.ticks(env, 0.1)); return (C.pose(env, name)[0] - a).norm(dim=-1) < 2e-4
        C.physics_step(env, C.ticks(env, max(args.settle - 0.25, 0.01))); pa = C.pose(env, name)[0]
        C.physics_step(env, C.ticks(env, 0.25)); p0, q0 = C.pose(env, name)
        resting = (p0 - pa).norm(dim=-1) < 2e-4; n = int(resting.sum())
        # (i) responds to a 1 mm lift
        up = p0.clone(); up[:, 2] += 1e-3; C.write_pose(env, name, up, q0)
        back = torch.zeros(N, dtype=torch.bool, device=dev)
        for _ in range(C.ticks(env, 0.1)):
            C.physics_step(env); back |= z() < p0[:, 2] + 5e-4
        C.write_pose(env, name, p0, q0); C.physics_step(env, C.ticks(env, 0.2))
        # (ii) 0.98 x weight, on the cases that are at rest again
        ok98 = resting & still(); z1 = z(); rise98 = torch.zeros(N, device=dev); C.set_force(env, name, 0.98 * W)
        for _ in range(nt):
            C.physics_step(env); rise98 = torch.maximum(rise98, z() - z1)
        C.set_force(env, name, None); C.write_pose(env, name, p0, q0); C.physics_step(env, C.ticks(env, 0.2))
        # (iii) 1.02 x weight, on the cases that are at rest again
        ok102 = resting & still(); z2 = z(); C.set_force(env, name, 1.02 * W); C.physics_step(env, nt); rise102 = z() - z2; C.set_force(env, name, None)
        sel = lambda x, ok: x[ok] if ok.any() else torch.zeros(1, device=dev)
        r98, lo, hi = float(sel(rise98, ok98).max()) * 1e3, float(sel(rise102, ok102).min()) * 1e3, float(sel(rise102, ok102).max()) * 1e3
        R.details[name] = dict(mass_kg=[float(m.min()), float(m.max())], resting=n, excluded_not_resting=N - n, not_falling_back=int((resting & ~back).sum()),
                               cases_098=int(ok98.sum()), cases_102=int(ok102.sum()), rise_098_mm_max=r98, rise_102_mm=[lo, hi], expected_102_mm=expected * 1e3)
        print(f"{name}: mass {float(m.mean()):.4f} kg, at rest {n}/{N}, falls back after 1 mm lift {int((resting & back).sum())}/{n},"
              f" rise at 0.98 W max {r98:.4f} mm ({int(ok98.sum())} cases), rise at 1.02 W {lo:.3f}..{hi:.3f} mm ({int(ok102.sum())} cases, free body {expected * 1e3:.3f})", flush=True)
        if n == 0:
            R.row("not checked", "calibrate: object at rest after reset", name, 0, 0, f"not at rest after {args.settle} s in any of {N} envs"); continue
        R.judge("C_ASLEEP", "calibrate: falls back after a 1 mm lift", name, ~back, resting, "no_fall_back_within_0.1s", "falls_back",
                f"{int((resting & ~back).sum())} did not fall back")
        R.judge("C_LIFTS_BELOW_WEIGHT", "calibrate: stays down under 0.98 x weight", name, rise98 > args.tol_mm * 1e-3, ok98,
                f"{r98:.4f}mm_rise_at_0.98W", f"{args.tol_mm}mm", f"rise {r98:.4f} mm")
        R.judge("C_NOT_FREE_BODY", "calibrate: rises as a free body under 1.02 x weight", name, (rise102 / expected - 1).abs() > args.rel_tol, ok102,
                f"{lo:.3f}..{hi:.3f}mm_rise_at_1.02W", f"{expected * 1e3:.3f}mm+-{int(args.rel_tol * 100)}%", f"rise {lo:.3f}..{hi:.3f} mm, free body {expected * 1e3:.3f} mm")
    return R.result()


def _expect(d):
    want = {"box": [], "frozen": ["C_ASLEEP", "C_NOT_FREE_BODY"], "hovering": ["C_ASLEEP"], "soft": ["C_LIFTS_BELOW_WEIGHT", "C_NOT_FREE_BODY"], "damped": ["C_NOT_FREE_BODY"]}
    bad = [f"{o}: findings {C.codes(d, o)}, expected {w}" for o, w in want.items() if C.codes(d, o) != w]
    return "; ".join(bad) or ("" if d["result"] == "fail" else f"result {d['result']}, expected fail")


SELFTEST = [("box_only", ["--cfg", "_selftest_scene:CleanCfg", "--objects", "box"],
             lambda d: "" if d["result"] == "pass" and not d["findings"] else f"clean box should pass, got {d['result']} {C.codes(d)}"),
            ("planted_faults", ["--cfg", "_selftest_scene:CleanCfg", "--objects", "box,frozen,hovering,soft,damped"], _expect)]
C.main(ap, __file__, check, SELFTEST, required=("objects",))
