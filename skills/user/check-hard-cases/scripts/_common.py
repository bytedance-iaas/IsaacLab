# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Shared plumbing for the check scripts: loading args, env loading, pose / mass / force helpers, stepping,
report (FINDING lines, JSON, exit code) and the --selftest runner. Plain python; isaaclab is imported only after the
simulator app is launched."""
import argparse, datetime, importlib, json, math, os, subprocess, sys, time, traceback

HERE = os.path.dirname(os.path.abspath(__file__))
LOAD_HELP = """loading (same for every check script):
  --deliv DIR       delivery folder, put on sys.path (the folder that holds the delivery's python package); the current
                    folder is on sys.path too, for modules of your own that an option names as MOD:FUNC
  --pre MODULE      optional module imported first (e.g. the package whose import registers the gym id)
  --cfg MOD:CLASS   env cfg class, instantiated with no arguments (required)
  --gym ID          gym id for gym.make(id, cfg=cfg); if omitted the cfg is given to ManagerBasedRLEnv directly
  --num_envs N      override cfg.scene.num_envs
  --half_step       halve cfg.sim.dt and double cfg.decimation (control step unchanged)
  --seed N          cfg.seed (default 2468)
  --device DEV      simulation device (default cuda:0)
  --out FILE        result JSON
output: one line per finding 'FINDING <code> object=.. measured=.. limit=.. cases=k/n' (k failing cases of n), last line
  'RESULT pass|fail|not_checked'; the same in the JSON, with the launch command, physics dt, decimation, num_envs, date
  and one row per check (status, cases, share passed, worst case) for the hand-off table. Exit code 0 pass, 1 fail, 2 not_checked. Nothing checked (no object, no
  case, a wrong name, an exception) is not_checked, never pass. Quaternions are (x, y, z, w) as in Isaac Lab 3.0.
  Actions: zeros of the env's action dimension (0 is fine). Objects are named by their key in the scene cfg and
  must be rigid objects; a member of a rigid object collection is named collection_key/member_key.
--selftest ignores the loading args, runs the check on a built-in scene (_selftest_scene.py) on a case that must pass
  and on planted faults that must be caught, prints 'SELFTEST ok' or 'SELFTEST failed: <what>', exit code 0 / 1."""


def parser(doc, default_out):
    ap = argparse.ArgumentParser(description=doc, epilog=LOAD_HELP, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--deliv", default=None, help=argparse.SUPPRESS); ap.add_argument("--pre", default="", help=argparse.SUPPRESS)
    ap.add_argument("--cfg", default=None, help=argparse.SUPPRESS); ap.add_argument("--gym", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--num_envs", type=int, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--half_step", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--seed", type=int, default=2468, help=argparse.SUPPRESS); ap.add_argument("--out", default=default_out, help=argparse.SUPPRESS)
    ap.add_argument("--device", default="cuda:0", help=argparse.SUPPRESS)
    ap.add_argument("--selftest", action="store_true", help="run the built-in self-test (see below)")
    return ap


def load(spec):
    """'pkg.mod:name' or 'pkg.mod:Class.method' -> the object"""
    mod, name = spec.split(":"); obj = importlib.import_module(mod)
    for part in name.split("."):
        obj = getattr(obj, part)
    return obj


def load_env(args):
    import gymnasium as gym
    sys.path.insert(0, os.getcwd())  # modules of yours named by --setup / --states / --success are found in the current folder
    if args.deliv:
        sys.path.insert(0, os.path.abspath(args.deliv))
    if args.pre:
        importlib.import_module(args.pre)
    cfg = load(args.cfg)()
    if args.num_envs:
        cfg.scene.num_envs = args.num_envs
    if args.half_step:
        cfg.sim.dt = cfg.sim.dt / 2; cfg.decimation = cfg.decimation * 2
    cfg.seed = args.seed
    if args.gym:
        return gym.make(args.gym, cfg=cfg).unwrapped
    from isaaclab.envs import ManagerBasedRLEnv
    return ManagerBasedRLEnv(cfg=cfg)


def main(ap, script, check, selftest_runs, required=()):
    """Parse, launch the simulator, load the env, run check(env, args, R) -> 'pass' | 'fail' | 'not_checked', report, exit."""
    known, _ = ap.parse_known_args()
    if known.selftest:
        sys.exit(selftest(script, selftest_runs))
    for r in ("cfg",) + tuple(required):
        if getattr(known, r) in (None, ""):
            ap.error(f"--{r} is required (or use --selftest)")
    args = ap.parse_args()
    from isaaclab.app import AppLauncher  # only the device is passed on: AppLauncher's own options would claim names such as --height
    launcher = AppLauncher({"device": args.device})  # keep the reference: the app lives as long as it does
    R = Report(os.path.splitext(os.path.basename(script))[0], args); env = None
    try:
        env = load_env(args); R.set_env(env, args)
        result = check(env, args, R)
    except BaseException as e:  # a check that could not run is "not checked", loudly
        traceback.print_exc(); print(f"ERROR {type(e).__name__}: {e}", flush=True)
        R.meta["error"] = f"{type(e).__name__}: {e}"; result = "fail" if R.findings else "not_checked"  # findings made before the error stand
        R.row("not checked", R.meta["script"] + " (did not run to the end)", "-", 0, 0, R.meta["error"][:200])
    code = R.finish(result); sys.stdout.flush(); sys.stderr.flush()
    try:
        env.close()
    except Exception:
        pass
    os._exit(code)  # SimulationApp.close() can swallow the exit code


# ------------------------------------------------------------------ reading and writing bodies
def T(env, x):
    import torch
    return torch.as_tensor(x, device=env.device, dtype=torch.float32)


def body(env, name):
    """'key' of a rigid object, or 'key/member' of a rigid object collection -> (asset, body index or None)"""
    if "/" in name:
        a = env.scene[name.split("/", 1)[0]]
        return a, a.body_names.index(name.split("/", 1)[1])
    return env.scene[name], None


def names(env, text):
    """comma-separated names -> list; each must be a rigid object of the scene or 'collection/member'"""
    out = [n for n in (text or "").split(",") if n]
    known = sorted(env.scene.rigid_objects.keys()) + [f"{c}/{m}" for c, a in env.scene.rigid_object_collections.items() for m in a.body_names]
    bad = [n for n in out if n not in known]
    if bad or not out:
        raise ValueError(f"not rigid objects of this scene: {bad}; rigid objects here: {known}")
    return out


def pose(env, name):
    a, i = body(env, name)
    if i is None:
        return a.data.root_pos_w.torch.clone(), a.data.root_quat_w.torch.clone()
    return a.data.body_link_pos_w.torch[:, i].clone(), a.data.body_link_quat_w.torch[:, i].clone()


def rot_deg(q, q0):
    """angle of the rotation between two (x,y,z,w) quaternions [deg]"""
    import torch
    return 2 * torch.acos((q * q0).sum(-1).abs().clamp(max=1.0)) * 180 / math.pi


def masses(env, name):
    """mass per env [kg] as the simulator has it"""
    import torch, warp as wp
    a, i = body(env, name)
    if i is not None:
        return a.data.body_mass.torch[:, i].clone().float()
    m = a.root_view.get_masses()
    m = m if isinstance(m, torch.Tensor) else wp.to_torch(m)
    return m.reshape(env.num_envs, -1)[:, 0].to(env.device).float()


def gravity(env):
    return math.sqrt(sum(float(x) ** 2 for x in env.sim.cfg.gravity))


def write_pose(env, name, pos, quat, zero_velocity=True):
    import torch
    (a, i), N = body(env, name), env.num_envs
    ids = torch.arange(N, device=env.device); p = torch.cat([pos, quat], -1); v = torch.zeros(N, 6, device=env.device)
    if i is None:
        a.write_root_pose_to_sim_index(root_pose=p, env_ids=ids)
        if zero_velocity:
            a.write_root_velocity_to_sim_index(root_velocity=v, env_ids=ids)
    else:
        a.write_body_link_pose_to_sim_index(body_poses=p.reshape(N, 1, 7), body_ids=[i], env_ids=ids)
        if zero_velocity:
            a.write_body_link_velocity_to_sim_index(body_velocities=v.reshape(N, 1, 6), body_ids=[i], env_ids=ids)


def set_force(env, name, f=None, pos_w=None):
    """world-frame force per env [N] (N,3), acting at world points pos_w (N,3) or at the centre of mass (None);
    f=None clears. Stays applied until changed (permanent wrench composer)."""
    import torch
    (a, i), N = body(env, name), env.num_envs
    f = torch.zeros(N, 3, device=env.device) if f is None else f
    a.permanent_wrench_composer.set_forces_and_torques_index(
        forces=f.reshape(N, 1, 3), torques=torch.zeros(N, 1, 3, device=env.device), positions=None if pos_w is None else pos_w.reshape(N, 1, 3),
        body_ids=None if i is None else [i], env_ids=torch.arange(N, device=env.device), is_global=True)


def physics_step(env, n=1, hook=None):
    """step the physics directly (no actions, no terminations, no auto-resets); hook() runs before each step"""
    for _ in range(n):
        if hook:
            hook()
        env.scene.write_data_to_sim(); env.sim.step(render=False); env.scene.update(env.physics_dt)


def ticks(env, seconds):
    return max(1, int(round(seconds / env.physics_dt)))


def zero_action(env):
    import torch, gymnasium as gym
    am = getattr(env, "action_manager", None)
    dim = int(am.total_action_dim) if am is not None else int(gym.spaces.flatdim(env.single_action_space))
    return torch.zeros(env.num_envs, dim, device=env.device)


def env_step(env, act):
    """one env.step; returns a bool mask of the envs that auto-reset inside this step"""
    before = env.episode_length_buf.clone()
    env.step(act)
    return env.episode_length_buf <= before


# ------------------------------------------------------------------ report
class Report:
    def __init__(self, script, args):
        self.out = args.out; self.findings = []; self.rows = []; self.details = {}; self.t0 = time.time()
        self.meta = dict(script=script, launch="python " + " ".join(sys.argv), cwd=os.getcwd(),
                         date=datetime.datetime.now().isoformat(timespec="seconds"))

    def set_env(self, env, args):
        self.meta.update(physics_dt=float(env.physics_dt), decimation=int(env.cfg.decimation), step_dt=float(env.step_dt),
                         num_envs=int(env.num_envs), half_step=bool(args.half_step), seed=args.seed)

    def finding(self, code, obj, measured, limit, k, n, **extra):
        self.findings.append(dict(code=code, object=obj, measured=measured, limit=limit, cases=f"{k}/{n}", k=int(k), n=int(n), **extra))
        print(f"FINDING {code} object={obj} measured={measured} limit={limit} cases={k}/{n}" +
              "".join(f" {a}={b}" for a, b in extra.items()), flush=True)

    def row(self, status, check, obj, n_pass, n, worst, limit="", code=None):
        """one line of the hand-off table. status: failed / not checked / passed; n_pass of n cases passed"""
        self.rows.append(dict(status=status, check=check, object=obj, cases=int(n), passed=int(n_pass),
                              share_passed=(round(n_pass / n, 4) if n else None), worst=worst, limit=limit, code=code))

    def judge(self, code, check, obj, bad, valid, measured, limit, worst, **extra):
        """bad, valid: bool tensors over cases. Adds the finding (if any bad) and the table row; returns failed?"""
        k, n = int((bad & valid).sum()), int(valid.sum())
        if n == 0:
            self.row("not checked", check, obj, 0, 0, "no valid case", limit); return False
        if k:
            self.finding(code, obj, measured, limit, k, n, **extra)
        self.row("failed" if k else "passed", check, obj, n - k, n, worst, limit, code); return k > 0

    def result(self):
        """fail if any row failed; pass if at least one row passed; otherwise not_checked"""
        st = {r["status"] for r in self.rows}
        return "fail" if "failed" in st else ("pass" if "passed" in st else "not_checked")

    def finish(self, result):
        d = dict(self.meta, result=result, wall_s=round(time.time() - self.t0, 1), findings=self.findings, rows=self.rows, details=self.details)
        with open(self.out, "w") as fh:
            json.dump(d, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
        print(f"RESULT {result}", flush=True)
        return {"pass": 0, "fail": 1, "not_checked": 2}[result]


# ------------------------------------------------------------------ self-test runner
def selftest(script, runs):
    """runs: list of (label, extra_args, expect); expect(result_json) -> '' if as expected, else the reason.
    Each run is a separate launch of `script` on the built-in scene; logs and JSONs go to ./selftest_<script>/."""
    wd = os.path.join(os.getcwd(), "selftest_" + os.path.splitext(os.path.basename(script))[0]); os.makedirs(wd, exist_ok=True)
    bad = []
    for label, extra, expect in runs:
        out = os.path.join(wd, label + ".json"); log = os.path.join(wd, label + ".log")
        if os.path.exists(out):
            os.remove(out)
        t = time.time()
        with open(log, "w") as fh:
            rc = subprocess.call([sys.executable, "-u", script, "--deliv", HERE] + extra + ["--out", out], stdout=fh, stderr=subprocess.STDOUT)
        if not os.path.exists(out):
            bad.append(f"{label}: no result (exit {rc}, see {log})"); print(f"selftest {label}: NO RESULT, exit {rc}", flush=True); continue
        d = json.load(open(out)); why = expect(d)
        if rc != {"pass": 0, "fail": 1, "not_checked": 2}[d["result"]]:
            why = (why + "; " if why else "") + f"exit code {rc} does not match result {d['result']}"
        print(f"selftest {label}: exit {rc}, result {d['result']}, findings {[(f['code'], f['object'], f['cases']) for f in d['findings']]}"
              f" -> {'as expected' if not why else 'NOT as expected: ' + why} ({time.time() - t:.0f} s)", flush=True)
        if why:
            bad.append(f"{label}: {why}")
    print("SELFTEST ok" if not bad else "SELFTEST failed: " + "; ".join(bad), flush=True)
    return 0 if not bad else 1


def codes(d, obj=None):
    return sorted({f["code"] for f in d["findings"] if obj is None or f["object"] == obj})
