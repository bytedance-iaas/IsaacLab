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

A world model is tied to the robot and not to the task it was trained on, so any run of either 29-DoF task writes
one that the other can start from (`--wm_init`): the robot side of `flat_env.py` is the one of the official port.
Two pretrained world models are published with this port, one per robot; see "Pretrained world models" below.

## Results

Evaluation: every env gets one constant command for 10 s (forward 0–1 m/s, lateral ±0.5 m/s, yaw ±1 rad/s, 10% of
the envs standing), nominal physics, deterministic policy. Errors are means over the steps after a 1 s settling time.
One RTX 4090, 4096 training envs, Newton.

29-DoF G1 (`train_flat.py`, `isaaclab` reward set):

| World model | Updates | Simulator steps | No fall | Planar velocity error | Yaw-rate error |
|---|---|---|---|---|---|
| from scratch | 1000 | 10.3 M | 1.00 | 0.052 m/s | 0.090 rad/s |
| from scratch | 5000 | 51.2 M | 1.00 | 0.033 m/s | 0.069 rad/s |
| from the published world model, not frozen | 1000 | 10.3 M | 1.00 | 0.042 m/s | 0.061 rad/s |
| from the published world model, not frozen | 5000 | 51.2 M | 1.00 | 0.024 m/s | 0.053 rad/s |

The published 29-DoF world model is the one a 5000-update walking run of this task writes, so no motion data is
involved in making it. Starting from it reaches the from-scratch 5000-update accuracy at about 1250 updates.

Stock `Isaac-Velocity-Flat-G1` (`stock_g1/`), SuperMimic from scratch against the stock PPO configuration, same
evaluation. "Reached" means no fall ≥ 0.99, planar error of the episode-mean velocity ≤ 0.08 m/s and yaw-rate error
≤ 0.10 rad/s:

| Method | Reached at (3 seeds) | Simulator steps | Wall clock |
|---|---|---|---|
| stock PPO | between 300 and 400 iterations | 29.5–39.3 M | 3.8–5.0 min |
| SuperMimic from scratch | 625, 1000, 1375 updates | 6.4–14.1 M | 3.7–7.7 min, of which about 2 min is `torch.compile` |
| SuperMimic from the published 37-DoF world model, not frozen | 375, 500, 375 updates | 3.8–5.1 M | 2.1–3.0 min plus the same compile time |

The 37-DoF world model published with this port comes from a 5000-update backward-walking run of this same task
(commands restricted to `vx` in [-1, 0] m/s), so it is a world model of the robot rather than of the task being
trained. Warm-started runs cross the bar at roughly half the updates of from-scratch ones in every seed. Staying
inside it is noisier than crossing it: counting instead the point after which no later checkpoint falls back out,
from scratch gives 1000, 1875 and 2000 updates against 375, 875 and 2250 warm-started, so the warm start helps the
median seed but does not make the run monotone.

After convergence both reach the same accuracy (episode-mean planar error 0.04 m/s).

Limits of these numbers: three seeds for the stock table and one per row for the 29-DoF table; PPO trains with the
stock random pushes and observation noise, SuperMimic without pushes, and the evaluation has neither; gait quality
is not compared; the policy reads the true state (root height and linear velocity included), which a real robot
does not provide.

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
meshes) and its USD from `convert_g1.py`; `SMPORT_CSV` holds the motion clips retargeted to the G1, one CSV per
clip. Only motion tracking needs those clips. The velocity tasks (flat and rough) need a `MotionLoader` just for
its forward kinematics, which come from the MJCF, so with no CSV present they fall back to a two-frame neutral
clip (`common.fk_motion`) and train on the robot assets alone.

The 35 meshes under `g1/assets/` are the ones in mjlab's published wheel, so a machine with network access can take
them from there instead of copying them: `pip download mjlab --no-deps -d /tmp/mjd`, unzip, and copy
`mjlab/asset_zoo/robots/unitree_g1/xmls/assets`. `g1.xml` itself must come from this port, because it keeps the 8
fixed tendons (the ankle pitch/roll limit couplings described in `il_env.py`) that mjlab 1.6.1 no longer carries.
`convert_g1.py` loads Kit, so Isaac Sim has to be importable; where it is installed next to the repository as
`_isaac_sim` rather than into the venv, run the script through `./isaaclab.sh -p` so that environment is sourced.

```bash
python scripts/supermimic_official/convert_g1.py $SMPORT_ROOT/g1/g1.xml $SMPORT_ROOT/g1_usd
# motion tracking (official task) and its evaluation
python scripts/supermimic_official/train.py --physics newton --out runs/track
python scripts/supermimic_official/evaluate.py --physics newton --run runs/track
# flat walking, optionally starting from a pretrained world model (any checkpoint of this robot also works)
python scripts/supermimic_flat/train_flat.py --physics newton --out runs/flat --wm_init wm_g1_flat.pt
python scripts/supermimic_flat/eval_flat.py --physics newton --run runs/flat
```

## Pretrained world models

Two world models are published with this port, one per robot. Neither was trained on motion data, so both can be
redistributed. A world model is tied to the robot, not to the task: each one starts any task of its robot.

| File | Robot | Trained on | Use it with |
|---|---|---|---|
| `wm_g1_flat.pt` | 29-DoF G1 of this port | velocity-command walking, 5000 updates | `train_flat.py`, `supermimic_official/train.py` |
| `wm_g1_stock.pt` | 37-DoF G1 of `Isaac-Velocity-Flat-G1` | backward walking only (`vx` in [-1, 0] m/s), 5000 updates | `stock_g1/train_stock.py` |

Pass one with `--wm_init <file>`; without it the world model trains from scratch. `--wm_freeze` additionally stops
it from training further, which does not work (see "Known limits of the method"). The measured effect of each is
the warm-start row of its table under "Results". QUICKSTART.md has the download commands.

## Motion data for the tracking task

The tracking task trains on motion data the user brings; none ships with the image or this repository (a
synthetic standing-and-arm-swinging clip is hosted for the QUICKSTART flow example -- it carries no licence
and is not a motion worth imitating). Where the data comes from -- own retargeting, logs of another G1
pipeline, a published dataset -- and under what licence terms is the user's own matter; anything that meets
the contract below trains.

**The CSV contract**, which `CsvMotion` asserts and `check_motions.py` checks: one file per clip, one row per
frame at 30 fps, with `7 + 29` columns -- root position xyz [m], root quaternion xyzw, then the 29 joint
positions [rad] in the `common.CSV_JOINTS` order. The loader resamples to 50 fps and differentiates for
velocities. `python scripts/supermimic_official/check_motions.py --dir <csv>` checks a directory stand-alone;
`train.py` runs the same check on every CSV the first time it is converted and refuses files that fail,
listing the reasons. `--skip_motion_check` converts them anyway, for motions the check's thresholds were not
calibrated for (they assume mostly upright clips; e.g. crawling trips the root-height check).

## Licenses

`../supermimic_official/supermimic/` is copied from HybridRobotics/supermimic (Apache-2.0, `LICENSE.supermimic`);
its `vendor/` files come from mjlab (Apache-2.0, `LICENSE.mjlab`). Each file names its source and the changes made
for the port in its header.
