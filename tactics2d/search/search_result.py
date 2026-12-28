# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Describe spatial search results and progress events."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal, NamedTuple

import numpy as np


class SearchTree(NamedTuple):
    """Tree nodes in insertion order, with XY, parent index and optional RRT* cost."""

    nodes: list[tuple]


class Roadmap(NamedTuple):
    """PRM points and weighted edges, with start and target at indices 0 and 1."""

    nodes: list[list[float]]
    edges: list[tuple[int, int, float]]


@dataclass(frozen=True, eq=False)
class SearchResult:
    """Outcome of a spatial search.

    The path holds node indices, XY points in metres or XY and heading in radians
    for Hybrid A*. A failed path has zero rows and infinite cost. Costs use the
    supplied graph weights or distance in metres for continuous motion.
    A partial path, when available, does not certify arrival at the target.
    """

    status: Literal["success", "no_path", "iteration_limit"]
    path: np.ndarray
    total_cost: float
    partial_path: np.ndarray | None = None
    structure: SearchTree | tuple[SearchTree, SearchTree] | Roadmap | None = None

    @property
    def success(self) -> bool:
        """Whether the planner reached its goal condition."""
        return self.status == "success"


@dataclass(frozen=True, eq=False)
class SearchEvent:
    """Progress within a phase, with the result attached only to the complete event."""

    phase: str
    iteration: int
    snapshot: dict
    result: SearchResult | None = None


SearchCallback = Callable[[SearchEvent], None]
