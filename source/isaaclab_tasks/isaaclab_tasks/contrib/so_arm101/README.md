# SO-ARM100 / SO-ARM101 tasks

Reach, lift a cube, and put a cube into a bin with the SO-ARM100 / SO-ARM101 arm. The robots and the reach and
lift tasks come from [isaac_so_arm101](https://github.com/MuammerBay/isaac_so_arm101) (BSD-3-Clause, `LICENSE`);
the pick-and-place task (`pnp/`) was added on top of it. This directory is the Isaac Lab 3.0 port of the Isaac
Lab 2.x version.

| Task id | Task | Default iterations |
|---|---|---|
| `Isaac-SO-ARM101-Reach-v0` | move the gripper to a commanded position | 1000 |
| `Isaac-SO-ARM101-Lift-Cube-v0` | pick up a cube and hold it at a commanded position | 1500 |
| `Isaac-SO-ARM101-PnP-Bin-v0` | pick up a cube and drop it into a bin | 1500 |

`-Play-v0` variants exist for each, and the reach and lift tasks also have `SO-ARM100` variants. The task ids are
the ones of the 2.x version. The tasks are registered in `isaaclab_tasks`, so the standard entry points work:

```bash
python scripts/reinforcement_learning/train.py --rl_library rsl_rl --task Isaac-SO-ARM101-Lift-Cube-v0
python scripts/reinforcement_learning/play.py --rl_library rsl_rl --task Isaac-SO-ARM101-Lift-Cube-Play-v0 --checkpoint <run>/model_1499.pt
```

The tasks run on PhysX, the backend they were tuned on; there is no Newton variant.

## Changes from the Isaac Lab 2.x version

Rewards, observations, terminations, events, robot parameters and PPO hyperparameters are unchanged. The port
changes only what Isaac Lab 3.0 requires, plus two fixes for problems that 3.0 introduced:

- **Quaternions** are in `(x, y, z, w)` order (robot, table and cube orientations).
- **Asset data** is read through `.torch`, and `root_state_w` slices are replaced by `root_pos_w` / `root_quat_w`.
- **Physics** is set explicitly to `PhysxCfg`, with the values the 2.x version set on `sim.physx`.
- **PPO configuration** uses the `actor` / `critic` model configs instead of the deprecated `policy` config.
- **Fixed base** (`robots/urdf_spawn.py`): the Isaac Sim 6 URDF importer fixes the base with a joint attached
  to the robot's top Xform, which is not a rigid body. PhysX anchors that joint in the first environment, and
  environments cloned by physics replication keep the anchor, so every arm but the first is pulled across the
  environment spacing and the simulation diverges. After conversion, the articulation root is moved onto the
  root joint and the joint is attached to the world, which is how the official SO-101 asset is authored.
- **Link paths**: the importer nests the links along the kinematic chain under `Geometry/`; the frame
  transformers use the full paths (`SO_ARM10x_BASE_LINK_PATH`, `SO_ARM10x_GRIPPER_LINK_PATH`).
- **Lift MDP terms** fall back to `isaaclab.envs.mdp` on attribute access instead of a star import. The star
  import loads scipy before the simulator starts; Kit forks at startup and scipy's OpenBLAS fork handler
  crashes it.

One difference could not be removed: the Isaac Sim 6 URDF importer no longer replaces cylinder collision shapes
with capsules (`replace_cylinders_with_capsules` is ignored), so the collision geometry of the arm differs from
the 2.x version.

## Known limits

- PPO only. No SAC configuration is provided for these tasks.
- `wrist_roll_pitch_so101_v2.stl` is 2.7 MB, above the repository's 2 MB pre-commit limit; it is committed as in
  the 2.x version.
