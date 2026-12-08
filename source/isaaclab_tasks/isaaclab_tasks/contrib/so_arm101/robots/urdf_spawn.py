# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Spawn a fixed-base URDF arm so that its base stays fixed in every cloned environment.

With ``fix_base=True`` the Isaac Sim 6 URDF importer puts the articulation root on the base link and
fixes the base with a joint whose ``body0`` is the robot's top Xform. That Xform is not a rigid body,
so PhysX anchors the joint at its world pose when it parses the first environment, and environments
cloned by physics replication keep that anchor: every arm but the one in ``env_0`` is pulled across
the environment spacing and the simulation blows up (PhysX warns "Cloning joints ... without a body
rel may cause issues").

The fix authors the root joint the way the official SO-101 asset does: the articulation root moves
from the base link onto the fixed joint, and the joint is attached to the world. The edit is written
as overrides in the root layer of the converted USD, so it is idempotent and leaves the generated
payloads untouched.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from isaaclab.sim import converters
from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd_file
from isaaclab.sim.utils import clone

if TYPE_CHECKING:
    from pxr import Usd

    from isaaclab.sim.spawners.from_files.from_files_cfg import UrdfFileCfg


def move_articulation_root_to_fixed_joint(usd_path: str) -> bool:
    """Put the articulation root on the world-fixed root joint of a converted URDF.

    Args:
        usd_path: The USD file written by :class:`~isaaclab.sim.converters.UrdfConverter`.

    Returns:
        True if the file was changed, False if it already had the root on the joint.
    """
    from pxr import Usd, UsdPhysics

    stage = Usd.Stage.Open(usd_path, Usd.Stage.LoadAll)
    root_link, joint = None, None
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI) and prim.HasAPI(UsdPhysics.RigidBodyAPI):
            root_link = prim
        elif prim.IsA(UsdPhysics.FixedJoint) and prim.GetName() == "root_joint":
            joint = prim
    if root_link is None or joint is None:
        return False
    stage.SetEditTarget(stage.GetRootLayer())
    _remove_articulation_root(root_link)
    UsdPhysics.ArticulationRootAPI.Apply(joint)
    UsdPhysics.FixedJoint(joint).GetBody0Rel().SetTargets([])
    stage.GetRootLayer().Save()
    return True


def _remove_articulation_root(prim: Usd.Prim):
    from pxr import UsdPhysics

    prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
    for name in prim.GetAppliedSchemas():
        if "ArticulationRootAPI" in name:
            prim.RemoveAppliedSchema(name)


@clone
def spawn_from_urdf_with_fixed_root_joint(
    prim_path: str,
    cfg: UrdfFileCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
) -> Usd.Prim:
    """Same as :func:`~isaaclab.sim.spawners.from_files.spawn_from_urdf`, with the root joint made clone-safe."""
    urdf_loader = converters.UrdfConverter(cfg)
    if cfg.fix_base:
        move_articulation_root_to_fixed_joint(urdf_loader.usd_path)
    return spawn_from_usd_file(prim_path, urdf_loader.usd_path, cfg, translation, orientation)
