# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Lane-level routing module."""

from typing import TYPE_CHECKING

from tactics2d.utils.lazy_imports import lazy_exports

from .cost_builder import (
    AveragedLengthCostBuilder,
    AveragedTravelTimeCostBuilder,
    CostBuilder,
    DistanceCostBuilder,
    NodeEdgeCostBuilder,
    RoutingCostFunction,
    RoutingCostMode,
    TravelTimeCostBuilder,
    build_cost_builder,
    build_cost_function,
)
from .route import Route, RouteSegment

if TYPE_CHECKING:
    from .route_extractor import (
        extract_all_lane_sequences,
        extract_lane_sequence,
        match_lane_for_state,
    )
    from .router import Router

__getattr__, __dir__ = lazy_exports(
    globals(),
    {
        "Router": ".router",
        "match_lane_for_state": ".route_extractor",
        "extract_lane_sequence": ".route_extractor",
        "extract_all_lane_sequences": ".route_extractor",
    },
    submodules=("algorithm_adapter", "graph_builder", "route_extractor", "router"),
)

__all__ = [
    "Route",
    "RouteSegment",
    "Router",
    "match_lane_for_state",
    "extract_lane_sequence",
    "extract_all_lane_sequences",
    "RoutingCostFunction",
    "RoutingCostMode",
    "CostBuilder",
    "DistanceCostBuilder",
    "TravelTimeCostBuilder",
    "AveragedLengthCostBuilder",
    "AveragedTravelTimeCostBuilder",
    "NodeEdgeCostBuilder",
    "build_cost_builder",
    "build_cost_function",
]
