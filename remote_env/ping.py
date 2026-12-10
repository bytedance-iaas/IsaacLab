"""Connectivity and latency check against a running env server: opens a session, resets, and times env steps.

    ENV_TOKEN=<token> python remote_env/ping.py --target <host>:<port> [--steps 200] [--streams 0]

Prints the round trip of a step as the learner sees it, the part of it the simulator took, and the bytes a step
moves, so a deployment can be checked without a training run."""

import argparse
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from client import RemoteVecEnv

p = argparse.ArgumentParser()
p.add_argument("--target", required=True, help="host:port of one env server")
p.add_argument("--steps", type=int, default=200, help="timed steps")
p.add_argument("--warmup", type=int, default=20, help="untimed steps first")
p.add_argument("--streams", type=int, default=0, help="extra TCP connections that carry large frames in parallel")
args = p.parse_args()

t0 = time.perf_counter()
env = RemoteVecEnv(args.target, os.environ["ENV_TOKEN"], streams=args.streams)
print(f"connected in {time.perf_counter() - t0:.2f}s: {env.cfg} server={env.session.server}", flush=True)
env.reset()
actions = torch.zeros(env.num_envs, env.num_actions)
rtt, srv = [], []
sent0, recv0 = env.session.bytes_sent, env.session.bytes_received
for i in range(args.warmup + args.steps):
    env.step(actions)
    if i == args.warmup - 1:
        sent0, recv0 = env.session.bytes_sent, env.session.bytes_received
    if i >= args.warmup:
        rtt.append(env.session.round_trip_s * 1e3)
        srv.append(env.session.server_s * 1e3)
up = (env.session.bytes_sent - sent0) / args.steps
down = (env.session.bytes_received - recv0) / args.steps
net = [r - s for r, s in zip(rtt, srv)]
q = lambda xs, f: sorted(xs)[min(len(xs) - 1, int(f * len(xs)))]  # noqa: E731
print(
    f"{args.steps} steps, {env.num_envs} envs, streams={args.streams}: "
    f"round trip mean {statistics.mean(rtt):.2f} ms, p50 {q(rtt, 0.5):.2f}, p95 {q(rtt, 0.95):.2f}, "
    f"max {max(rtt):.2f}; "
    f"simulator {statistics.mean(srv):.2f} ms; network+codec {statistics.mean(net):.2f} ms; "
    f"{up / 1e6:.2f} MB up + {down / 1e6:.2f} MB down per step",
    flush=True,
)
env.close()
