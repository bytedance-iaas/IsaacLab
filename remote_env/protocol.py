"""Request vocabulary shared by the remote Isaac Lab env server (server.py) and client (client.py).

The two ends talk over a HeteroPulse session of this App. Tensors cross as CPU torch tensors in HeteroPulse's wire
format (a JSON header plus raw buffers; nothing is pickled, so the far side cannot make this process run code).
The App's code fingerprint is a hash of this file, so a server refuses a client whose copy of it differs.

Requests (op, arguments) and replies:
    init                              -> num_envs, num_actions, action_scale, max_episode_length, is_finite_horizon,
                                         robot: {soft_limits, default_pos}
    reset                             -> obs: {group: tensor}, log: {name: float}
    get_obs                           -> obs
    step actions                      -> obs, rew, dones, log, [time_outs], [final_idx, final: {group: tensor}]
    set_episode_len episode_length_buf -> {}
"""

import hashlib
import pathlib

import torch
from heteropulse import session

NAME = "isaac-lab-env"
VERSION = 1
DEFAULT_PORT = 18990


def _fingerprint() -> str:
    return hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest()[:16]


APP = session.App(NAME, VERSION, code=_fingerprint())


def cpu(value):
    """Detached, contiguous CPU copies of every tensor in a (nested) dict; other values pass through."""
    if torch.is_tensor(value):
        return value.detach().contiguous().cpu()
    if hasattr(value, "items"):
        return {str(k): cpu(v) for k, v in value.items()}
    return value
