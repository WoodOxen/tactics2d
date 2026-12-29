# Copyright (C) 2024, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Dataset parser module."""

from typing import TYPE_CHECKING

from tactics2d.utils.lazy_imports import lazy_exports

from .trajectory_parse_result import TrajectoryParseResult

LEVELX_DATASETS = ("highD", "inD", "rounD", "exiD", "uniD")

if TYPE_CHECKING:
    from .parse_argoverse2 import Argoverse2Parser
    from .parse_citysim import CitySimParser
    from .parse_dlp import DLPParser
    from .parse_driveinsightd import DriveInsightDParser
    from .parse_interaction import InteractionParser
    from .parse_levelx import LevelXParser
    from .parse_ngsim import NGSIMParser
    from .parse_nuplan import NuPlanParser
    from .parse_nuscenes import NuScenesParser, NuScenesRecording
    from .parse_womd import WOMDParser

__getattr__, __dir__ = lazy_exports(
    globals(),
    {
        "Argoverse2Parser": ".parse_argoverse2",
        "CitySimParser": ".parse_citysim",
        "DLPParser": ".parse_dlp",
        "DriveInsightDParser": ".parse_driveinsightd",
        "InteractionParser": ".parse_interaction",
        "LevelXParser": ".parse_levelx",
        "NGSIMParser": ".parse_ngsim",
        "NuPlanParser": ".parse_nuplan",
        "NuScenesParser": ".parse_nuscenes",
        "NuScenesRecording": ".parse_nuscenes",
        "WOMDParser": ".parse_womd",
    },
    submodules=("boundary_references", "participant_spec", "trajectory_assembly", "womd_proto"),
)

__all__ = [
    "Argoverse2Parser",
    "CitySimParser",
    "DLPParser",
    "InteractionParser",
    "LevelXParser",
    "NGSIMParser",
    "NuPlanParser",
    "NuScenesParser",
    "NuScenesRecording",
    "WOMDParser",
    "DriveInsightDParser",
    "LEVELX_DATASETS",
    "TrajectoryParseResult",
]
