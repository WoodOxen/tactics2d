# Copyright (C) 2025, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Search algorithms module.

This module provides various path planning algorithms including:
- A* and Hybrid A* for graph-based search with/without vehicle dynamics
- Dijkstra's algorithm for shortest paths
- D* Lite for dynamic environment planning
- RRT and RRT* for sampling-based planning
- MCTS for decision-making under uncertainty
"""

from .a_star import AStar
from .d_star import DStar
from .dijkstra import Dijkstra
from .graph_utils import grid_to_csr
from .hybrid_a_star import HybridAStar
from .mcts import MCTS
from .prm import PRM
from .rrt import RRT
from .rrt_connect import RRTConnect
from .rrt_star import RRTStar
from .search_result import Roadmap, SearchCallback, SearchEvent, SearchResult, SearchTree

__all__ = [
    "AStar",
    "HybridAStar",
    "Dijkstra",
    "DStar",
    "PRM",
    "RRT",
    "RRTStar",
    "RRTConnect",
    "MCTS",
    "grid_to_csr",
    "SearchResult",
    "SearchEvent",
    "SearchCallback",
    "SearchTree",
    "Roadmap",
]
