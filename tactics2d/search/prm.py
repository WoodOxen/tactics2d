# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Build and search a probabilistic roadmap."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from numpy.typing import ArrayLike
from scipy.sparse import csr_matrix
from scipy.spatial import KDTree

from .graph_search import shortest_path
from .graph_utils import _validate_sampling_bounds
from .search_result import Roadmap, SearchCallback, SearchEvent, SearchResult


def _adjacency(n_nodes, edges):
    if not edges:
        return csr_matrix((n_nodes, n_nodes))
    source, target, weights = zip(*edges)
    # Construct both directions explicitly, including any zero-length edges.
    return csr_matrix(
        (weights + weights, (source + target, target + source)), shape=(n_nodes, n_nodes)
    )


def _neighborhoods(points, k_nearest, radius):
    tree = KDTree(points)
    # Bound temporary storage even if the radius covers the whole roadmap.
    for offset in range(0, len(points), 256):
        batch = points[offset : offset + 256]
        if radius is None:
            _, indices = tree.query(batch, k=min(k_nearest + 1, len(points)))
            yield from indices
        else:
            # Scalar queries historically visited neighbors in KDTree traversal order.
            yield from tree.query_ball_point(batch, radius, return_sorted=False)


class PRM:
    """Probabilistic roadmap planning.

    !!! quote "Reference"
        Kavraki, Lydia E., et al. "Probabilistic roadmaps for path planning in high-dimensional configuration spaces." IEEE transactions on Robotics and Automation 12.4 (1996): 566-580.
    """

    @staticmethod
    def plan(
        start: ArrayLike,
        target: ArrayLike,
        boundary: ArrayLike,
        obstacles: Any,
        collide_fn: Callable[[ArrayLike, ArrayLike, Any], bool],
        n_samples: int = 1000,
        k_nearest: int = 10,
        connection_radius: float | None = None,
        max_iter: int = 100000,
        callback: SearchCallback | None = None,
    ) -> SearchResult:
        """Sample XY positions, connect collision-free segments and search the roadmap.

        Args:
            start: Starting XY coordinates in metres.
            target: Goal XY coordinates in metres.
            boundary: Sampling bounds [xmin, xmax, ymin, ymax] in metres.
            obstacles: Environment passed to the collision checker.
            collide_fn: Return True if the segment (p1, p2) collides with obstacles.
            n_samples: Number of additional points. Blocked points can remain isolated.
            k_nearest: Neighbor count per node when no radius is supplied. Either
                endpoint can select an undirected edge.
            connection_radius: Optional neighborhood radius in metres.
            max_iter: Heap-pop budget for graph search after roadmap construction.
            callback: Receive sampling, connecting, searching and completion events.

        Returns:
            A search result with an XY path, length in metres and the weighted roadmap.
            Nodes 0 and 1 are start and target. A failed search returns an empty path.

        Raises:
            ValueError: For invalid bounds, endpoints outside them or nonpositive parameters.
        """
        xmin, xmax, ymin, ymax = _validate_sampling_bounds(start, target, boundary)
        nodes = [np.asarray(start).tolist(), np.asarray(target).tolist()]
        if n_samples <= 0:
            raise ValueError(f"n_samples must be positive, got {n_samples}")
        if k_nearest <= 0:
            raise ValueError(f"k_nearest must be positive, got {k_nearest}")
        if connection_radius is not None and connection_radius <= 0:
            raise ValueError(f"connection_radius must be positive, got {connection_radius}")
        if max_iter <= 0:
            raise ValueError(f"max_iter must be positive, got {max_iter}")

        edges = []

        def emit(phase, iteration, result=None, **details):
            state = dict(
                n_nodes=len(nodes),
                n_edges=len(edges),
                nodes=nodes.copy(),
                edges=edges.copy(),
                **details,
            )
            callback(SearchEvent(phase, iteration, state, result))

        if callback is None:
            nodes.extend(np.random.uniform([xmin, ymin], [xmax, ymax], (n_samples, 2)).tolist())
        else:
            for iteration in range(1, n_samples + 1):
                nodes.append([np.random.uniform(xmin, xmax), np.random.uniform(ymin, ymax)])
                emit("sampling", iteration, current_sample=nodes[-1].copy())

        points = np.asarray(nodes, dtype=float)
        checked = set()
        for i, neighbors in enumerate(_neighborhoods(points, k_nearest, connection_radius)):
            for j in neighbors:
                if i == j:
                    continue
                # Only radius neighborhoods are symmetric. A nearest neighbor
                # may be selected exclusively by the higher-indexed node.
                if connection_radius is None:
                    a, b = sorted((i, int(j)))
                    if (a, b) in checked:
                        continue
                    checked.add((a, b))
                elif i < j:
                    a, b = i, int(j)
                else:
                    continue
                if not collide_fn(points[a], points[b], obstacles):
                    distance = np.linalg.norm(points[a] - points[b])
                    edges.append((a, b, float(distance)))
            if callback is not None and i % 10 == 0:
                emit("connecting", i, current_node=nodes[i].copy())

        def on_expand(iteration, index, cost):
            if iteration % 100 == 0:
                emit(
                    "searching", iteration, current_node=nodes[index].copy(), current_distance=cost
                )

        route, iterations = shortest_path(
            _adjacency(len(nodes), edges),
            0,
            1,
            max_iter=max_iter,
            on_expand=on_expand if callback is not None else None,
            keep_zero_edges=True,
        )
        result = SearchResult(
            route.status, points[route.path], route.total_cost, structure=Roadmap(nodes, edges)
        )
        if callback is not None:
            emit(
                "complete",
                iterations,
                result,
                current_node=nodes[1].copy() if result.success else None,
                current_distance=result.total_cost if result.success else None,
            )
        return result
