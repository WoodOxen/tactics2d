# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Plan paths with RRT-Connect."""

from __future__ import annotations

from typing import Any, Callable

from numpy.typing import ArrayLike

from .rrt import RRT
from .sampling_tree import plan_trees
from .search_result import SearchCallback, SearchResult


class RRTConnect(RRT):
    """This class implements the RRT-Connect algorithm.

    RRT-Connect grows two trees simultaneously from start and goal, attempting
    to connect them for faster path finding.

    !!! quote "Reference"
        Kuffner, James J., and Steven M. LaValle. "RRT-connect: An efficient
        approach to single-query path planning." Proceedings 2000 ICRA.
        Millennium Conference. IEEE International Conference on Robotics and
        Automation. Symposia Proceedings (Cat. No. 00CH37065). Vol. 2.
        IEEE, 2000.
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
        callback: SearchCallback | None = None,
    ) -> SearchResult:
        """Grow alternating trees until a collision-free edge links them.

        Args:
            start: Starting XY coordinates in metres.
            target: Goal XY coordinates in metres.
            boundary: Sampling bounds [xmin, xmax, ymin, ymax] in metres.
            obstacles: Environment passed to the collision checker.
            collide_fn: Return True if the segment (p1, p2) collides with obstacles.
            extension_step: Maximum extension towards each sample in metres.
            max_iter: Maximum number of samples, including rejected extensions.
            callback: Receive an event per accepted extension and one completion event.

        Returns:
            A search result with an XY path and its length in metres on success.
            The start and goal trees store (x, y, parent_index) nodes.
            A search that exhausts its budget returns an empty path.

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
            int(max_iter),
            callback,
            bidirectional=True,
        )
