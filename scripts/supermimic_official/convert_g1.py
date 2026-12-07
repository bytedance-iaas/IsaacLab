# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Convert mjlab's G1 MJCF (the model official SuperMimic trains on) to USD, once, with Kit.

usage: python convert_g1.py <g1.xml> <out_dir>
"""

import sys

from isaaclab.app import AppLauncher

app = AppLauncher(headless=True).app

from isaaclab.sim.converters import MjcfConverter, MjcfConverterCfg  # noqa: E402

xml, out = sys.argv[1], sys.argv[2]
cfg = MjcfConverterCfg(
    asset_path=xml,
    usd_dir=out,
    fix_base=False,
    self_collision=True,  # mjlab's FULL_COLLISION keeps self contacts
    import_physics_scene=False,
    force_usd_conversion=True,
)
conv = MjcfConverter(cfg)
print("USD:", conv.usd_path, flush=True)
app.close()
