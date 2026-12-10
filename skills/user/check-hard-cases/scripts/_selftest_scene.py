# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Built-in scene for the check scripts' --selftest (manager-based, 16 envs, no actions). Import after the app is launched.

Per env (table top at z = 0, quaternions x,y,z,w), every body with sleep threshold 0:
  box         4 cm cube, 18 g, on the flat table                                  -> must pass every check
  frozen      same cube, kinematic (does not respond to anything)                  -> calibrate_force: C_ASLEEP
  hovering    same cube with gravity disabled in its rigid-body properties: it stays where a pose write puts it
              and answers a force like the box                                     -> calibrate_force: C_ASLEEP
  soft        same cube with a compliant contact (100 N/m): it sits 1.8 mm deep in its support, which gives the
              weight back as soon as a force unloads it        -> calibrate_force: C_LIFTS_BELOW_WEIGHT, C_NOT_FREE_BODY
  damped      same cube with linear damping 20 /s                                  -> calibrate_force: C_NOT_FREE_BODY
  ball, kicked, peg_hi, peg_lo   planted faults for checks not shipped here; they stay in the scene so that it is the
                                 same scene the shipped self-tests were validated on
"""
import math

import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab_physx.physics import PhysxCfg

COL = sim_utils.PhysxCollisionPropertiesCfg(contact_offset=0.001, rest_offset=0.0)
MAT = sim_utils.PhysxRigidBodyMaterialCfg(static_friction=0.5, dynamic_friction=0.4, restitution=0.0)


def _static_box(pos, size, mat=MAT, rot=(0.0, 0.0, 0.0, 1.0), name="S"):
    return AssetBaseCfg(prim_path="{ENV_REGEX_NS}/" + name, init_state=AssetBaseCfg.InitialStateCfg(pos=pos, rot=rot),
                        spawn=sim_utils.CuboidCfg(size=size, collision_props=COL, physics_material=mat))


SOFT = sim_utils.PhysxRigidBodyMaterialCfg(static_friction=0.5, dynamic_friction=0.4, restitution=0.0,
                                           compliant_contact_stiffness=100.0, compliant_contact_damping=2.0)


def _body(name, pos, shape, mass, rot=(0.0, 0.0, 0.0, 1.0), mat=MAT, **rigid):
    kw = dict(rigid_props=sim_utils.PhysxRigidBodyPropertiesCfg(sleep_threshold=0.0, **rigid), mass_props=sim_utils.MassPropertiesCfg(mass=mass),
              collision_props=COL, physics_material=mat)
    spawn = sim_utils.SphereCfg(radius=shape, **kw) if isinstance(shape, float) else sim_utils.CuboidCfg(size=shape, **kw)
    return RigidObjectCfg(prim_path="{ENV_REGEX_NS}/" + name, spawn=spawn, init_state=RigidObjectCfg.InitialStateCfg(pos=pos, rot=rot))


def _walls(x0, y0, mat, tag):
    h, t, w = 0.015, 0.010, 0.040  # depth, wall thickness, opening
    o = w / 2 + t / 2
    return {f"wall_{tag}_{i}": _static_box((x0 + dx, y0 + dy, h / 2), size, mat, name=f"Wall_{tag}_{i}")
            for i, (dx, dy, size) in enumerate([(o, 0, (t, w + 2 * t, h)), (-o, 0, (t, w + 2 * t, h)),
                                                (0, o, (w, t, h)), (0, -o, (w, t, h))])}


TILT = math.radians(1.0)  # slab turned about x by -TILT: its top faces slightly toward +y, so a ball rolls toward +y
SLAB_C = (0.3, -0.25, 0.03)
BALL_R = 0.02


def _on_slab(x):
    n = (0.0, math.sin(TILT), math.cos(TILT)); c = (x, SLAB_C[1], SLAB_C[2])
    return tuple(c[i] + n[i] * (0.01 + BALL_R) for i in range(3))


HI = sim_utils.PhysxRigidBodyMaterialCfg(static_friction=1.1, dynamic_friction=1.1, restitution=0.0, friction_combine_mode="average")
LO = sim_utils.PhysxRigidBodyMaterialCfg(static_friction=0.1, dynamic_friction=0.1, restitution=0.0, friction_combine_mode="min")
PEG = (0.039, 0.039, 0.020)


@configclass
class SceneCfg(InteractiveSceneCfg):
    table = _static_box((0.0, 0.0, -0.05), (1.2, 0.8, 0.1), name="Table")
    slab = _static_box(SLAB_C, (0.3, 0.3, 0.02), rot=(-math.sin(TILT / 2), 0.0, 0.0, math.cos(TILT / 2)), name="Slab")
    box = _body("Box", (-0.3, -0.2, 0.02), (0.04, 0.04, 0.04), 0.018)
    frozen = _body("Frozen", (-0.3, 0.0, 0.02), (0.04, 0.04, 0.04), 0.018, kinematic_enabled=True)
    hovering = _body("Hovering", (-0.3, 0.2, 0.02), (0.04, 0.04, 0.04), 0.018, disable_gravity=True)
    soft = _body("Soft", (-0.45, 0.0, 0.02), (0.04, 0.04, 0.04), 0.018, mat=SOFT)
    damped = _body("Damped", (-0.45, -0.2, 0.02), (0.04, 0.04, 0.04), 0.018, linear_damping=20.0)
    ball = _body("Ball", _on_slab(0.3), BALL_R, 0.03)
    kicked = _body("Kicked", (-0.45, 0.2, 0.02), (0.04, 0.04, 0.04), 0.018)
    peg_hi = _body("PegHi", (0.0, 0.25, 0.010), PEG, 0.018)
    peg_lo = _body("PegLo", (0.3, 0.25, 0.010), PEG, 0.018)
    dome = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=2000.0))

    def __post_init__(self):
        for k, v in {**_walls(0.0, 0.25, HI, "hi"), **_walls(0.3, 0.25, LO, "lo")}.items():
            setattr(self, k, v)


@configclass
class ActionsCfg:
    pass


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        box = ObsTerm(func=mdp.root_pos_w, params={"asset_cfg": SceneEntityCfg("box")})

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    reset = EventTerm(func=mdp.reset_scene_to_default, mode="reset")


@configclass
class RewardsCfg:
    alive = RewTerm(func=mdp.is_alive, weight=0.0)


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class CleanCfg(ManagerBasedRLEnvCfg):
    scene: SceneCfg = SceneCfg(num_envs=16, env_spacing=2.0)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    events: EventCfg = EventCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = 60.0
        self.sim.dt = 1.0 / 240.0
        self.sim.render_interval = self.decimation
        self.sim.physics = PhysxCfg()


@configclass
class ShortCfg(CleanCfg):
    """episodes of 3 steps: every env auto-resets inside any window (a check must then say not_checked)"""
    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 0.05


def kick_after_first_reset(env, env_ids):
    """planted fault: the first reset of a launch is clean, every later one leaves the 'kicked' cube sliding"""
    import torch
    n = getattr(env, "_selftest_resets", 0); env._selftest_resets = n + 1
    if n >= 1:
        v = torch.zeros(len(env_ids), 6, device=env.device); v[:, 0] = 0.2
        env.scene["kicked"].write_root_velocity_to_sim_index(root_velocity=v, env_ids=env_ids)


@configclass
class KickEventCfg(EventCfg):
    kick = EventTerm(func=kick_after_first_reset, mode="reset")


@configclass
class KickCfg(CleanCfg):
    events: KickEventCfg = KickEventCfg()


# ---- success functions and constructed states for success_audit's self-test
def true_at_reset(env):
    """planted fault: true whenever the box exists"""
    return env.scene["box"].data.root_pos_w.torch[:, 2] > -1.0


def box_lifted(env):
    """box centre more than 5 cm above the table (it rests at 2 cm)"""
    return env.scene["box"].data.root_pos_w.torch[:, 2] - env.scene.env_origins[:, 2] > 0.05


def box_lifted_loose(env):
    """planted fault: tolerance too loose, already true 3 cm above the table"""
    return env.scene["box"].data.root_pos_w.torch[:, 2] - env.scene.env_origins[:, 2] > 0.03


def states(env):
    import torch
    a = env.scene["box"]; ids = torch.arange(env.num_envs, device=env.device)

    def put(z):
        def f(e):
            p = a.data.root_pos_w.torch.clone(); p[:, 2] = e.scene.env_origins[:, 2] + z
            a.write_root_pose_to_sim_index(root_pose=torch.cat([p, a.data.root_quat_w.torch.clone()], -1), env_ids=ids)
            a.write_root_velocity_to_sim_index(root_velocity=torch.zeros(len(ids), 6, device=e.device), env_ids=ids)
        return f
    yield "box_on_table", put(0.02), False
    yield "box_10cm_up", put(0.10), True
    yield "box_4cm_up", put(0.04), False
