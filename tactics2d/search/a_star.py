# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""A* algorithm implementations."""

from __future__ import annotations

from typing import Callable

from numpy.typing import ArrayLike
from scipy.sparse import csr_matrix

from .graph_search import grid_path, shortest_path
from .search_result import SearchCallback, SearchResult


class AStar:
    """This class implements the A* algorithm.

    !!! quote "Reference"
        Hart, Peter E., Nils J. Nilsson, and Bertram Raphael. "A formal basis for the heuristic determination of minimum cost paths." IEEE transactions on Systems Science and Cybernetics 4.2 (1968): 100-107.
    """

    @staticmethod
    def plan(
        start: ArrayLike,
        target: ArrayLike,
        boundary: ArrayLike,
        graph: csr_matrix,
        heuristic_fn: Callable[[ArrayLike, ArrayLike], float],
        grid_resolution: float,
        max_iter: int = 100000,
        callback: SearchCallback | None = None,
    ) -> SearchResult:
        """Plan between XY points on a grid with resolution in metres.

        Boundary order is xmin, xmax, ymin, ymax. Include a heuristic in raster coordinates.
        The result contains world coordinates and the accumulated edge cost.
        max_iter limits heap pops. A callback receives search and completion events.
        """
        return grid_path(
            start, target, boundary, graph, grid_resolution, max_iter, callback, heuristic_fn
        )

    @staticmethod
    def plan_graph(
        start_idx: int,
        target_idx: int,
        graph: csr_matrix,
        heuristic_fn: Callable[[int, int], float],
        max_iter: int = 100000,
        callback: SearchCallback | None = None,
    ) -> SearchResult:
        """Plan on a directed weighted graph and return node indices. The heuristic receives node indices.

        Stored zero entries are ignored. Equal priorities break ties by node index.
        max_iter limits heap pops. A callback receives search and completion events.
        """
        return shortest_path(
            graph,
            start_idx,
            target_idx,
            max_iter=max_iter,
            callback=callback,
            heuristic_fn=heuristic_fn,
        )[0]
