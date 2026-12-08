# SuperMimic on Isaac Lab: motion tracking and command-driven flat walking

[SuperMimic](https://github.com/HybridRobotics/supermimic) is a world-model method for humanoid control: it learns a
dynamics model of the robot from simulator data and optimizes the policy through rollouts inside that model. The
official code trains one task, motion tracking, on mjlab.

This directory and `../supermimic_official` add two things:

1. **`../supermimic_official`**: the official code running on Isaac Lab 3.0 (PhysX or Newton).
2. **This directory**: a task path that needs no reference motion and trains flat-ground walking from velocity
   commands. This is our addition; the official code cannot do it.

## What the official code does and where it stops

Every part of the official task layer reads a reference motion: the reward tracks it, the terminations compare the
robot against it, episodes start from its frames, and its world-model environment asserts that the first task is the
motion task. The official code does have a velocity-command channel, but it is a second goal encoder trained on the
same tracking reward: the command is the reference motion's root velocity plus uniform noise of ±0.5 m/s, and the
motion task must keep part of the batch. Measured on the port (Newton, 10000 updates, half the envs on the velocity
channel), that channel walks without falling but follows the command with a planar velocity error of 0.26–0.35 m/s.

## What this directory adds

The algorithm is unchanged: the world model, its learner, the replay buffer, the policy learner and the training loop
are the official files. Only the task layer is replaced.

| File | Role |
|---|---|
| `flat_task.py` | Reward and fall rule of the velocity task as differentiable functions of the robot state, so that the same code scores a simulator step and an imagined step. Two reward sets: `isaaclab` (terms and weights of Isaac Lab's `G1FlatEnvCfg`; the two terms that read the foot contact sensor are replaced by state-only versions) and `paper` (SuperMimic Table A.6). |
| `flat_wm_env.py` | World-model environment without a reference motion: the goal is the velocity command stored with the start state. Same surface as the official `WorldModelEnv`. |
| `flat_runner.py` | Subclass of the official runner: one velocity task, the command stored in the replay buffer, no motion-timeline start sampling. |
| `flat_env.py`, `flat_cfg.py` | The task on the robot of the official port (29-DoF G1): uniform velocity commands, standing resets, fall termination. |
| `train_flat.py`, `eval_flat.py` | Training and evaluation on that robot. |
| `stock_g1/` | The same path on Isaac Lab's stock `Isaac-Velocity-Flat-G1` task (37-DoF G1, Newton), with the simulator side untouched. Forward kinematics come from the MuJoCo model inside the Newton solver, so no extra robot file is needed. `eval_stock.py` evaluates SuperMimic and rsl-rl PPO checkpoints with one protocol. |

Because the robot side of `flat_env.py` is the one of the official port, a world model trained on motion tracking
loads directly and can be used as the starting point of the walking task (see Pretrained world models).

## Results

Evaluation: every env gets one constant command for 10 s (forward 0–1 m/s, lateral ±0.5 m/s, yaw ±1 rad/s, 10% of
the envs standing), nominal physics, deterministic policy. Errors are means over the steps after a 1 s settling time.
One RTX 4090, 4096 training envs, Newton.

29-DoF G1 (`train_flat.py`, `isaaclab` reward set), one seed per row:

| World model | Updates | Simulator steps | No fall | Planar velocity error | Yaw-rate error |
|---|---|---|---|---|---|
| from scratch | 1000 | 10.3 M | 1.00 | 0.052 m/s | 0.090 rad/s |
| from scratch | 5000 | 51.2 M | 1.00 | 0.033 m/s | 0.069 rad/s |
| from a motion-tracking run, not frozen | 500 | 5.1 M | 1.00 | 0.057 m/s | 0.063 rad/s |
| from a motion-tracking run, not frozen | 5000 | 51.2 M | 1.00 | 0.018 m/s | 0.041 rad/s |

Stock `Isaac-Velocity-Flat-G1` (`stock_g1/`) against the stock PPO configuration, same evaluation, 3 seeds per row.
"Reached" means no fall ≥ 0.99, planar error of the episode-mean velocity ≤ 0.08 m/s and yaw-rate error ≤ 0.10 rad/s,
at an evaluation whose successor also meets them. The pretrained row has 4 runs: 3 start from a world model trained
on backward walking, 1 from a world model trained on the forward task itself; the two sources give the same result.

| Method | Reached at | Simulator steps | Wall clock |
|---|---|---|---|
| stock PPO | 400–550 iterations | 39.3–54.1 M | 5.0–6.8 min |
| SuperMimic, world model from scratch | 1000–1375 updates | 10.3–14.1 M | 7.2–9.1 min |
| SuperMimic, pretrained world model | 375–500 updates | 3.9–5.1 M | 3.8–4.5 min |

The SuperMimic wall clock includes about 2 min of `torch.compile` on the first run of a configuration. After
convergence the methods reach the same accuracy (episode-mean planar error 0.04–0.06 m/s).

Limits of these numbers: PPO trains with the stock random pushes and observation noise, SuperMimic without pushes,
and the evaluation has neither; evaluations are 50 PPO iterations or 125 SuperMimic updates apart; gait quality is not
compared; the policy reads the true state (root height and linear velocity included), which a real robot does not
provide.

## Pretrained world models

A world model describes one robot, not one task: trained on one task, it is a better starting point for another task
on the same robot than a random one. Two are provided as files that hold only the world model (weights and input
normalization), no policy:

| File | Robot | Trained on | Verified on |
|---|---|---|---|
| `supermimic_wm_g1_29dof_tracking.pt` | 29-DoF G1 of the official port | motion tracking, 40 LAFAN1 clips, 20000 updates (2.35 h) | forward walking (`train_flat.py`) |
| `supermimic_wm_g1_37dof_backward.pt` | 37-DoF G1 of `Isaac-Velocity-Flat-G1` | backward walking (`--vx=-1.0,0.0`), 5000 updates (28 min) | forward walking (`stock_g1/train_stock.py`) |

Pass a file with `--wm_init`. The world model keeps training; the policy starts from scratch. Any checkpoint written
by a SuperMimic run also works as `--wm_init`. A world model only fits the robot it was trained on (joints, actuator
gains, action scale, control period).

## Known limits of the method

- A frozen world model does not work: the policy exploits its errors. The world model has to keep training with the
  policy, so it speeds training up but is not a stand-alone simulator.
- External pushes are outside the world-model state; `stock_g1/train_stock.py` turns the stock pushes off unless
  `--keep_push` is given.
- The reward has to be computable from the robot state. Contact-sensor terms need a state-only substitute.

## Usage

Dependencies on top of an Isaac Lab 3.0 environment: `tensordict`, `tyro`, `mujoco`.

Stock task (no extra assets):

```bash
python scripts/supermimic_flat/stock_g1/train_stock.py --out runs/stock_sm --max_updates 5000
python scripts/supermimic_flat/stock_g1/eval_stock.py --kind sm --run runs/stock_sm
python scripts/supermimic_flat/stock_g1/eval_stock.py --kind ppo --run logs/rsl_rl/g1_flat/<run>
```

29-DoF G1 of the official port. `SMPORT_ROOT` (default `~/smport`) holds `g1/g1.xml` (mjlab's G1 MJCF with its
meshes) and its USD from `convert_g1.py`; `SMPORT_CSV` holds the LAFAN1 clips retargeted to the G1, one CSV per clip
(the walking task only reads the kinematic tree through one of them).

```bash
python scripts/supermimic_official/convert_g1.py $SMPORT_ROOT/g1/g1.xml $SMPORT_ROOT/g1_usd
# motion tracking (official task) and its evaluation
python scripts/supermimic_official/train.py --physics newton --out runs/track
python scripts/supermimic_official/evaluate.py --physics newton --run runs/track
# flat walking, optionally starting from the world model of the tracking run
python scripts/supermimic_flat/train_flat.py --physics newton --out runs/flat --wm_init runs/track/ckpt_020000.pt
python scripts/supermimic_flat/eval_flat.py --physics newton --run runs/flat
```

## Licenses

`../supermimic_official/supermimic/` is copied from HybridRobotics/supermimic (Apache-2.0, `LICENSE.supermimic`);
its `vendor/` files come from mjlab (Apache-2.0, `LICENSE.mjlab`). Each file names its source and the changes made
for the port in its header.
