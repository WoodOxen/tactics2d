# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Road segment generators."""

from .branch import Fork, Merge
from .interface import attach_lanes_to_interface
from .intersection.generator import Intersection
from .ramp.generator import EntranceRamp, ExitRamp
from .road import Road
from .roundabout.generator import Roundabout
from .transition import RoadTransition, TransitionSearchError, TransitionSearchResult

__all__ = [
    "Road",
    "RoadTransition",
    "TransitionSearchError",
    "TransitionSearchResult",
    "Fork",
    "Merge",
    "ExitRamp",
    "EntranceRamp",
    "Intersection",
    "Roundabout",
    "attach_lanes_to_interface",
]
