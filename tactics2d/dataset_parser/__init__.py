# Copyright (C) 2024, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Read recorded trajectories and maps.

Parsers that accept `time_range` include both endpoints in milliseconds.
Each dataset has its own participant classes, `type_` labels and default
dimensions in meters. `ParticipantFilter` matches labels or lowercase class
names. If a parser identifies all vehicles as `vehicle`, a type filter cannot
distinguish buses from cars.
"""

from typing import TYPE_CHECKING

from tactics2d.utils.lazy_imports import lazy_exports

from .trajectory_parse_result import TrajectoryParseResult

LEVELX_DATASETS = ("highD", "inD", "rounD", "exiD", "uniD")

if TYPE_CHECKING:
    from .citysim_catalog import CitySimCatalog
    from .parse_argoverse2 import Argoverse2Parser
    from .parse_citysim import CitySimParser
    from .parse_dlp import DLPParser
    from .parse_driveinsightd import DriveInsightDParser
    from .parse_interaction import InteractionParser
    from .parse_levelx import LevelXParser
    from .parse_ngsim import NGSIMParser
    from .parse_nuplan import NuPlanParser
    from .parse_nuscenes import NuScenesParser, NuScenesRecording
    from .parse_swiftraj import SWIFTrajParser
    from .parse_womd import WOMDParser

_LAZY = {
    "Argoverse2Parser": ".parse_argoverse2",
    "CitySimCatalog": ".citysim_catalog",
    "CitySimParser": ".parse_citysim",
    "DLPParser": ".parse_dlp",
    "DriveInsightDParser": ".parse_driveinsightd",
    "InteractionParser": ".parse_interaction",
    "LevelXParser": ".parse_levelx",
    "NGSIMParser": ".parse_ngsim",
    "NuPlanParser": ".parse_nuplan",
    "NuScenesParser": ".parse_nuscenes",
    "NuScenesRecording": ".parse_nuscenes",
    "SWIFTrajParser": ".parse_swiftraj",
    "WOMDParser": ".parse_womd",
}

__getattr__, __dir__ = lazy_exports(globals(), _LAZY)
__all__ = ["LEVELX_DATASETS", "TrajectoryParseResult", *_LAZY]
