# Copyright (c) 2024-2025, Muammer Bay (LycheeAI), Louis Le Lay
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""This sub-module contains the functions that are specific to the lift environments."""

from .observations import *  # noqa: F401, F403
from .rewards import *  # noqa: F401, F403
from .terminations import *  # noqa: F401, F403


def __getattr__(name: str):
    """Fall back to :mod:`isaaclab.envs.mdp` for the common terms.

    A star import of :mod:`isaaclab.envs.mdp` would load every lazily exported term at config time, scipy
    among them, before the simulator starts; Kit then forks at startup and scipy's OpenBLAS fork handler
    crashes it. Resolving the names on access keeps the config import light.
    """
    import isaaclab.envs.mdp as _mdp

    return getattr(_mdp, name)

