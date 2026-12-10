"""PPO or SAC (--agent) with remote Isaac Lab 3.0 env servers (server.py). Mirrors the stock rsl_rl train
entrypoint's runner setup. --target takes one address or a comma-separated list of env shards (e.g. several CPU
servers on this host)."""

import argparse
import functools
import importlib.metadata as metadata
import os
import sys
import time
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import warp as wp

wp.config.enable_backward = False
import torch

p = argparse.ArgumentParser()
p.add_argument("--task", default="Isaac-Velocity-Flat-G1")
p.add_argument(
    "--agent",
    default="rsl_rl_cfg_entry_point",
    help="rsl_rl_cfg_entry_point (PPO), rsl_rl_sac_cfg_entry_point (SAC) or rsl_rl_flashsac_cfg_entry_point (FlashSAC)",
)
p.add_argument("--target", required=True, help="host:port[,host:port...]")
p.add_argument(
    "--async_collect", type=int, default=1, help="1: with more than one shard, shards step without a per-step barrier"
)
p.add_argument(
    "--mode",
    choices=["serial", "overlap"],
    default="serial",
    help="serial: collect, then update (PPO, SAC, FlashSAC); overlap: update while collecting (PPO: the previous "
    "rollout's update, async_runner.learn_overlap; SAC: each step's share of the gradient steps, sac_overlap.py)",
)
p.add_argument("--behav_w_max", type=float, default=2.0, help="PPO overlap: drop samples with pi_prox/pi_behav above")
p.add_argument(
    "--streams",
    type=int,
    default=0,
    help="extra TCP connections per env server that carry large frames in parallel; 0 uses the one connection",
)
p.add_argument("--iters", type=int, default=1500)
p.add_argument("--seed", type=int, default=42)
p.add_argument("--device", default="cuda:0")
p.add_argument("--run_name", default="remote")
p.add_argument(
    "--npu_hf32",
    type=int,
    default=1,
    help="NPU learner: 1 lets matmul run in reduced precision (HF32, the counterpart of TF32 on CUDA), 0 keeps FP32",
)
p.add_argument(
    "--resume", default=None, help="checkpoint to continue from (PPO; SAC restarts with an empty replay buffer)"
)
args = p.parse_args()

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import resolve_task_config

sys.argv = sys.argv[:1]
env_cfg, agent_cfg = resolve_task_config(args.task, args.agent)
from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg

agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, metadata.version("rsl-rl-lib"))
agent_cfg.device = args.device
agent_cfg.max_iterations = args.iters
agent_cfg.seed = args.seed
import types

import async_runner
import rsl_rl.runners
import sac_overlap
from multi_env import MultiRemoteVecEnv

torch.manual_seed(args.seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(args.seed)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
if args.device.startswith("npu"):
    import torch_npu  # noqa: F401

    torch.npu.matmul.allow_hf32 = bool(args.npu_hf32)
    print("npu matmul allow_hf32:", torch.npu.matmul.allow_hf32, flush=True)
env = MultiRemoteVecEnv(args.target.split(","), os.environ["ENV_TOKEN"], streams=args.streams)
print("connected:", env.cfg, "agent:", agent_cfg.class_name, flush=True)
log_dir = os.path.join(
    "logs", "rsl_rl", agent_cfg.experiment_name, datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + "_" + args.run_name
)
runner = getattr(rsl_rl.runners, agent_cfg.class_name)(env, agent_cfg.to_dict(), log_dir=log_dir, device=args.device)
if args.mode == "overlap":
    alg_name = type(runner.alg).__name__
    if alg_name == "SAC":
        runner.learn = types.MethodType(sac_overlap.learn_interleaved, runner)
    elif alg_name == "PPO":
        runner.learn = types.MethodType(
            functools.partial(async_runner.learn_overlap, behav_w_max=args.behav_w_max), runner
        )
    else:
        sys.exit(f"--mode overlap supports PPO and SAC, not {alg_name}")
elif args.async_collect and len(env.shards) > 1:
    runner.learn = types.MethodType(async_runner.learn, runner)
start_it = 0
if args.resume:
    runner.load(args.resume)
    start_it = runner.current_learning_iteration
    print("resumed at iteration", start_it, flush=True)
t0 = time.time()
runner.learn(num_learning_iterations=args.iters - start_it, init_at_random_ep_len=True)
print(f"TRAIN_DONE total {time.time() - t0:.1f}s for {args.iters} iters", flush=True)
env.close()
