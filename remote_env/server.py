"""Isaac Lab 3.0 env server over HeteroPulse: reuses the stock train entrypoint to launch the sim and build the env,
then swaps the rsl_rl runners for an env-only stub whose learn() serves the env as a resident HeteroPulse session
(all sim calls on the main thread). The server is algorithm-agnostic: the same process serves PPO and SAC learners,
one at a time; with ENV_PERSIST set it stays up after a learner leaves and serves the next one."""

import os
import sys
import time

import warp as wp

wp.config.enable_backward = False
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import protocol
from heteropulse import server as hp_server
from heteropulse import session

PORT = int(os.environ.get("ENV_PORT", str(protocol.DEFAULT_PORT)))


def _scalar_logs(extras):
    out = {}
    for k, v in (extras.get("log") or {}).items():
        out[k] = float(v.float().mean()) if torch.is_tensor(v) else float(v)
    return out


class EnvHandler:
    """Serves one Isaac Lab env to one learner at a time; every request runs on the thread that serves."""

    def __init__(self, env):
        self.env = env
        self.nstep = 0
        self.tbusy = 0.0

    def handle(self, request):
        op = request["op"]
        if op == "step":
            t0 = time.perf_counter()
            out = self._step(request["actions"])
            self.nstep += 1
            self.tbusy += time.perf_counter() - t0
            if self.nstep % 500 == 0:
                print(f"[server] steps={self.nstep} sim/step={self.tbusy / self.nstep * 1e3:.1f}ms", flush=True)
            return out
        if op == "init":
            return self._init()
        if op == "reset":
            obs, extras = self.env.reset()
            return {"obs": protocol.cpu(obs), "log": _scalar_logs(extras)}
        if op == "get_obs":
            return {"obs": protocol.cpu(self.env.get_observations())}
        if op == "set_episode_len":
            self.env.episode_length_buf = request["episode_length_buf"].to(self.env.device)
            return {}
        raise ValueError(f"unknown op {op!r}")

    def _init(self):
        env = self.env
        # SAC derives per-joint action scaling from these (rsl_rl SAC._compute_action_scaling)
        robot = env.unwrapped.scene["robot"]
        scale = 1.0
        for term in env.unwrapped.action_manager._terms.values():
            if isinstance(getattr(term.cfg, "scale", None), (float, int)):
                scale = float(term.cfg.scale)
                break
        return {
            "num_envs": env.num_envs,
            "num_actions": env.num_actions,
            "action_scale": scale,
            "max_episode_length": int(env.max_episode_length),
            "is_finite_horizon": bool(env.unwrapped.cfg.is_finite_horizon),
            "robot": protocol.cpu(
                {
                    "soft_limits": robot.data.soft_joint_pos_limits[0].float(),
                    "default_pos": robot.data.default_joint_pos[0].float(),
                }
            ),
        }

    def _step(self, actions):
        env = self.env
        obs, rew, dones, extras = env.step(actions.to(env.device))
        out = {"obs": obs, "rew": rew, "dones": dones, "log": _scalar_logs(extras)}
        if "time_outs" in extras:
            out["time_outs"] = extras["time_outs"]
        if env.unwrapped.cfg.compute_final_obs:
            idx = extras["time_outs"].nonzero().squeeze(-1)
            out["final_idx"] = idx
            if "time_outs_obs" in extras:
                out["final"] = {k: v[idx] for k, v in extras["time_outs_obs"].items()}
        return protocol.cpu(out)

    def close(self):
        pass


def serve(self, *a, **k):
    env = self.env
    token = os.environ["ENV_TOKEN"]
    hp_server.configure_logging()
    session.serve_resident(
        "0.0.0.0",
        PORT,
        EnvHandler(env),
        protocol.APP,
        token=token,
        persist=bool(os.environ.get("ENV_PERSIST")),
        device=str(env.device),
        quickack=True,
        on_ready=lambda port: print(f"[server] env ready num_envs={env.num_envs} listening on :{port}", flush=True),
    )
    raise SystemExit(0)


class EnvOnlyRunner:
    """Stands in for OnPolicyRunner / OffPolicyRunner: keeps the env, builds no policy or replay buffer."""

    def __init__(self, env, train_cfg, log_dir=None, device="cpu"):
        self.env = env

    def add_git_repo_to_log(self, *a, **k):
        pass

    learn = serve


import rsl_rl.runners as R

R.OnPolicyRunner = R.OffPolicyRunner = EnvOnlyRunner
from isaaclab_rl.entrypoints import run_train_cli

sys.exit(run_train_cli(sys.argv[1:]))
