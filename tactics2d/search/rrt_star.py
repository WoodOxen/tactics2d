# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Plan paths with RRT*."""

from __future__ import annotations

from typing import Any, Callable

from numpy.typing import ArrayLike

from .rrt import RRT
from .sampling_tree import plan_trees
from .search_result import SearchCallback, SearchResult


class RRTStar(RRT):
    """This class implements the RRT* algorithm.

    !!! quote "Reference"
        Karaman, Sertac, and Emilio Frazzoli. "Sampling-based algorithms for optimal motion planning." The international journal of robotics research 30.7 (2011): 846-894.
    """

    @staticmethod
    def plan(
        start: ArrayLike,
        target: ArrayLike,
        boundary: ArrayLike,
        obstacles: Any,
        collide_fn: Callable[[ArrayLike, ArrayLike, Any], bool],
        extension_step: float = 1.0,
        max_iter: int = 100000,
        radius: float = 3.0,
        callback: SearchCallback | None = None,
    ) -> SearchResult:
        """Grow a costed tree and stop at the first feasible connection.

        Args:
            start: Starting XY coordinates in metres.
            target: Goal XY coordinates in metres.
            boundary: Sampling bounds [xmin, xmax, ymin, ymax] in metres.
            obstacles: Environment passed to the collision checker.
            collide_fn: Return True if the segment (p1, p2) collides with obstacles.
            extension_step: Maximum extension towards each sample in metres.
            max_iter: Maximum number of samples, including rejected extensions.
            radius: RRT* neighborhood radius in metres for choosing parents and rewiring.
            callback: Receive an event per accepted extension and one completion event.

        Returns:
            A search result with an XY path and its length in metres on success.
            The search tree stores (x, y, parent_index, cost) nodes, where cost
            is the path length in metres from the root after rewiring.
            A search that exhausts its budget returns an empty path.
            Its last explored branch is available separately in ``partial_path``.

        Raises:
            ValueError: If the bounds are invalid or either endpoint lies outside them.
        """
        return plan_trees(
            start,
            target,
            boundary,
            obstacles,
            collide_fn,
            extension_step,
            max_iter,
            callback,
            radius=radius,
        )
