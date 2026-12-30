# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Plan paths with D* Lite."""

from __future__ import annotations

import heapq
from typing import Callable

import numpy as np
from numpy.typing import ArrayLike
from scipy.sparse import csr_matrix

from .graph_search import neighbors
from .graph_utils import SearchGrid
from .search_result import SearchCallback, SearchEvent, SearchResult

_FP_TOLERANCE = 1e-12


class DStar:
    """This class implements the D* Lite algorithm for dynamic path planning.

    !!! quote "Reference"
        Stentz, Anthony. The D* Algorithm for Real-Time Planning of Optimal Traverses. No. CMURITR9437. 1994.
        Koenig, Sven, and Maxim Likhachev. "Improved fast replanning for robot navigation in unknown terrain." Proceedings 2002 IEEE international conference on robotics and automation (Cat. No. 02CH37292). Vol. 1. IEEE, 2002.
    """

    @staticmethod
    def plan(
        start: ArrayLike,
        target: ArrayLike,
        boundary: ArrayLike,
        graph: csr_matrix,
        heuristic_fn: Callable[[ArrayLike, ArrayLike], float],
        grid_resolution: float,
        max_iter: int = 1000000,  # Increased for complex graphs, especially 8-connectivity
        callback: SearchCallback | None = None,
    ) -> SearchResult:
        """Plan on an undirected grid with bounds xmin, xmax, ymin, ymax.

        Inputs and the resulting XY path are in metres. The heuristic receives
        grid coordinates and should be a consistent lower bound on travel cost.
        Equal-key queue entries each count towards max_iter. If the budget
        expires with a potentially cheaper route queued, return iteration_limit.
        Each event reports the current D* consistency state.
        """
        graph = graph.tocsr()
        grid = SearchGrid(boundary, grid_resolution, graph)
        source = grid.index(grid.position(start, "start"))
        goal = grid.index(grid.position(target, "target"))
        size = graph.shape[0]
        g = np.full(size, np.inf)
        rhs = np.full(size, np.inf)
        source_xy = grid.coordinates(source)
        estimates = [heuristic_fn(grid.coordinates(i), source_xy) for i in range(size)]
        queue = []
        active = {}
        iteration = 0

        def key(node):
            value = min(g[node], rhs[node])
            return value + estimates[node], value

        def best_successor(node):
            best, minimum = None, np.inf
            for other, weight in neighbors(graph, node):
                cost = weight + g[other]
                if cost < minimum - _FP_TOLERANCE:
                    best, minimum = other, cost
            return best, minimum

        def update(node):
            if node != goal:
                rhs[node] = best_successor(node)[1]
            active.pop(node, None)
            if g[node] != rhs[node] and abs(g[node] - rhs[node]) > _FP_TOLERANCE:
                active[node] = key(node)
                heapq.heappush(queue, (*active[node], node))

        def emit(node, result=None):
            in_queue = np.zeros(size, dtype=bool)
            in_queue[list(active)] = True
            snapshot = dict(
                current_idx=node,
                current_coords=grid.coordinates(node) if node is not None else None,
                open_set_size=len(active),
                g=g.copy(),
                rhs=rhs.copy(),
                in_queue=in_queue,
                width=grid.width,
                height=grid.height,
                start_idx=source,
                target_idx=goal,
            )
            callback(
                SearchEvent(
                    "complete" if result is not None else "searching", iteration, snapshot, result
                )
            )

        rhs[goal] = 0.0
        update(goal)
        while queue and iteration < max_iter:
            k1, k2, node = heapq.heappop(queue)
            if active.get(node) != (k1, k2):
                continue
            if (k1, k2) > key(source) and g[source] == rhs[source]:
                break
            iteration += 1
            # Equal-key entries count until an update changes or invalidates their key.
            if g[node] > rhs[node] + _FP_TOLERANCE:
                g[node] = rhs[node]
                for other, _ in neighbors(graph, node):
                    update(other)
            elif g[node] < rhs[node] - _FP_TOLERANCE:
                g[node] = np.inf
                update(node)
                for other, _ in neighbors(graph, node):
                    update(other)
            if callback is not None:
                emit(node)

        # A finite rhs can describe the first detour found. A cheaper unfinished
        # path must still traverse an edge into the source. Its cost is bounded
        # below by both the queue estimate and the cost of that last edge.
        settled = np.isfinite(rhs[source])
        if settled and g[source] != rhs[source] and iteration >= max_iter:
            last_edge = min((w for _, w in neighbors(graph, source)), default=np.inf)
            settled = all(
                max(estimate, cost + last_edge) >= rhs[source] - _FP_TOLERANCE
                for node, (estimate, cost) in active.items()
                if node != source and g[node] != rhs[node]
            )
        path = [source]
        while settled and path[-1] != goal and len(path) <= size:
            other, _ = best_successor(path[-1])
            if other is None:
                break
            path.append(other)
        if path[-1] == goal:
            result = SearchResult("success", grid.world_path(path), float(rhs[source]))
        else:
            status = "iteration_limit" if iteration >= max_iter and active else "no_path"
            result = SearchResult(status, np.empty((0, 2)), np.inf)
        if callback is not None:
            emit(goal if result.success else None, result)
        return result
