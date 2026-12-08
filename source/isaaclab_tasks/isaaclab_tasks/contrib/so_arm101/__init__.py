# Copyright (c) 2024-2025, Muammer Bay (LycheeAI), Louis Le Lay
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""SO-ARM100 / SO-ARM101 arm tasks: reach, lift a cube, and put a cube into a bin.

From `isaac_so_arm101 <https://github.com/MuammerBay/isaac_so_arm101>`_ (BSD-3-Clause, see ``LICENSE``),
ported from Isaac Lab 2.x to 3.0. The tasks run on PhysX, the backend they were tuned on.
"""

from . import lift, pnp, reach  # noqa: F401  registers the task ids
