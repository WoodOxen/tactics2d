# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Generator module."""

from .generate_grid_map import GridMapGenerator
from .generate_parking_lot import ParkingLotGenerator
from .generate_racing_track import RacingTrackGenerator
from .road_segment.branch.generator import Fork, Merge
from .road_segment.interface import attach_lanes_to_interface
from .road_segment.intersection.generator import Intersection
from .road_segment.ramp.generator import EntranceRamp, ExitRamp
from .road_segment.road import Road
from .road_segment.roundabout.generator import Roundabout
from .road_segment.transition.generator import (
    RoadTransition,
    TransitionSearchError,
    TransitionSearchResult,
)
from .rules.lane_marking_rules import get_standard, set_standard

__all__ = [
    "RacingTrackGenerator",
    "ParkingLotGenerator",
    "GridMapGenerator",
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
    "set_standard",
    "get_standard",
]
