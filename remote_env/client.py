"""rsl_rl VecEnv that forwards to a remote Isaac Lab env served by server.py, over a HeteroPulse session."""

import contextlib
import time
from types import SimpleNamespace

import protocol
import torch
from heteropulse import session
from rsl_rl.env import VecEnv
from tensordict import TensorDict


def _robot_view(robot, action_scale):
    """Just enough of env.unwrapped (scene['robot'] and the action scale) for SAC's action scaling."""
    data = SimpleNamespace(
        soft_joint_pos_limits=robot["soft_limits"].unsqueeze(0), default_joint_pos=robot["default_pos"].unsqueeze(0)
    )
    term = SimpleNamespace(cfg=SimpleNamespace(scale=action_scale))
    return SimpleNamespace(
        scene={"robot": SimpleNamespace(data=data)}, action_manager=SimpleNamespace(_terms={"action": term})
    )


def open_env_session(target: str, token: str, streams: int = 0, timeout: float = 600.0, wait: float = 600.0):
    """Open a session on the env server at target, waiting up to `wait` seconds for it to start listening.

    A server that refuses the session (wrong token, another learner connected, other code) fails at once."""
    deadline = time.monotonic() + wait
    announced = False
    while True:
        try:
            return session.open_session(
                target,
                protocol.APP,
                token=token,
                streams=streams,
                connect_timeout_s=10,
                request_timeout_s=timeout,
                quickack=True,
            )
        except ConnectionError as e:
            if time.monotonic() >= deadline:
                raise
            if not announced:
                print(f"[client] waiting for {target}: {e}", flush=True)
                announced = True
            time.sleep(2.0)


class RemoteVecEnv(VecEnv):
    def __init__(self, target: str, token: str, streams: int = 0, timeout: float = 600.0):
        self.session = open_env_session(target, token, streams=streams, timeout=timeout)
        info = self.session.call("init")
        self.unwrapped = _robot_view(info["robot"], info["action_scale"])
        self.num_envs = info["num_envs"]
        self.num_actions = info["num_actions"]
        self.max_episode_length = info["max_episode_length"]
        self.cfg = {k: v for k, v in info.items() if k != "robot"}
        self.device = "cpu"
        self._episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long)

    def _obs(self, groups):
        return TensorDict(dict(groups), batch_size=[self.num_envs])

    @property
    def episode_length_buf(self):
        return self._episode_length_buf

    @episode_length_buf.setter
    def episode_length_buf(self, v):
        self._episode_length_buf = v
        self.session.call("set_episode_len", episode_length_buf=protocol.cpu(v))

    def reset(self):
        r = self.session.call("reset")
        return self._obs(r["obs"]), {"log": r.get("log", {})}

    def get_observations(self):
        return self._obs(self.session.call("get_obs")["obs"])

    def step(self, actions):
        r = self.session.call("step", actions=protocol.cpu(actions.float()))
        extras = {"log": r.get("log", {})}
        if "time_outs" in r:
            extras["time_outs"] = r["time_outs"]
        obs = self._obs(r["obs"])
        if "final_idx" in r:
            idx = r["final_idx"]
            final = obs.clone() if len(idx) else obs
            if len(idx):
                for k in final.keys():
                    final[k][idx] = r["final"][k]
            extras["time_outs_obs"] = final
        return obs, r["rew"], r["dones"], extras

    def close(self):
        with contextlib.suppress(OSError):
            self.session.close()
