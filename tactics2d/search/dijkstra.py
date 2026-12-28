# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Dijkstra algorithm implementation."""

from __future__ import annotations

from numpy.typing import ArrayLike
from scipy.sparse import csr_matrix

from .graph_search import grid_path, shortest_path
from .search_result import SearchCallback, SearchResult


class Dijkstra:
    """This class implements the Dijkstra algorithm.

    !!! quote "Reference"
        Dijkstra, Edsger W. "A note on two problems in connexion with graphs."
        Edsger Wybe Dijkstra: his life, work, and legacy. 2022. 287-290.
    """

    @staticmethod
    def plan(
        start: ArrayLike,
        target: ArrayLike,
        boundary: ArrayLike,
        graph: csr_matrix,
        grid_resolution: float,
        max_iter: int = 100000,
        callback: SearchCallback | None = None,
    ) -> SearchResult:
        """Plan between XY points on a grid with resolution in metres.

        Boundary order is xmin, xmax, ymin, ymax.
        The result contains world coordinates and the accumulated edge cost.
        max_iter limits heap pops. A callback receives search and completion events.
        """
        return grid_path(start, target, boundary, graph, grid_resolution, max_iter, callback)

    @staticmethod
    def plan_graph(
        start_idx: int,
        target_idx: int,
        graph: csr_matrix,
        max_iter: int = 100000,
        callback: SearchCallback | None = None,
    ) -> SearchResult:
        """Plan on a directed weighted graph and return node indices.

        Stored zero entries are ignored. Equal priorities break ties by node index.
        max_iter limits heap pops. A callback receives search and completion events.
        """
        return shortest_path(graph, start_idx, target_idx, max_iter=max_iter, callback=callback)[0]
