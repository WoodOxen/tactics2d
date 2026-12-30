# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Main routing entry point."""

from typing import TYPE_CHECKING, Callable, Dict, Iterable, Optional, Sequence

import numpy as np

from tactics2d.geometry import polyline
from tactics2d.map.element import Map

from .cost_builder import RoutingCostFunction
from .route import Route, RouteSegment

if TYPE_CHECKING:
    from .graph_builder import RoutingGraph


class Router:
    """A lane-level routing interface.

    Args:
        algorithm: Search backend name. Supported values are ``"dijkstra"``
            and ``"a_star"``.
        include_neighbors: Whether lateral neighbor lanes should be added to
            the routing graph as lane-change candidates.
        lane_change_penalty: Unified lane-change penalty alias for built-in
            presets. It maps to ``lane_change_penalty`` for ``distance`` and
            ``time``, to ``lane_change_cost`` for ``lanelet2_distance`` and
            ``lanelet2_time``, and to ``change_penalty`` for
            ``apollo_inspired`` unless explicitly overridden in
            ``cost_kwargs``.
        cost_mode: Built-in routing cost preset. Supported modes include
            ``distance``, ``time``, ``lanelet2_distance``,
            ``lanelet2_time``, and ``apollo_inspired``. Their implementation
            mechanism is provided by concrete ``CostBuilder`` subclasses.
        cost_fn: Optional custom routing cost callback. When provided, it
            overrides ``cost_mode`` and receives
            ``(map_, from_lane, to_lane, relation)``.
        cost_kwargs: Keyword arguments forwarded to the selected built-in cost
            preset.
        heuristic_builder: Optional A* heuristic builder. Defaults to the
            lane-center distance scaled by a lower bound on cost per metre.
            Custom heuristics must be consistent with the chosen edge costs.
        participant: Restrict routing to lanes accessible to ``car``, ``bus``,
            ``emergency``, ``bicycle`` or ``pedestrian``. With a participant,
            each endpoint must be within 20 metres of an accessible lane.
            The default ``None`` keeps unrestricted lane selection.
    """

    def __init__(
        self,
        algorithm: str = "dijkstra",
        include_neighbors: bool = True,
        lane_change_penalty: float = 0.0,
        cost_mode: str = "distance",
        cost_fn: Optional[RoutingCostFunction] = None,
        cost_kwargs: Optional[Dict[str, float]] = None,
        heuristic_builder: Optional[Callable[[Map, object], Callable[[int, int], float]]] = None,
        close_gaps: bool = False,
        max_gap: float = 2.5,
        max_heading_diff_deg: float = 45.0,
        participant: Optional[str] = None,
    ):
        self.participant = participant
        self.algorithm = algorithm
        self.include_neighbors = include_neighbors
        self.lane_change_penalty = lane_change_penalty
        self.cost_mode = cost_mode
        self.cost_fn = cost_fn
        self.cost_kwargs = cost_kwargs or {}
        self.heuristic_builder = heuristic_builder
        self.close_gaps = close_gaps
        self.max_gap = max_gap
        self.max_heading_diff_deg = max_heading_diff_deg

    def plan(self, map_: Map, start: Sequence[float], goal: Sequence[float]) -> Route:
        """Plan one route on the current map between two XY points in metres."""
        return self.plan_many(map_, [(start, goal)])[0]

    def plan_many(
        self, map_: Map, requests: Iterable[tuple[Sequence[float], Sequence[float]]]
    ) -> list[Route]:
        """Plan an ordered batch of routes on one unchanged map.

        Args:
            map_: Map whose geometry, topology and permissions stay fixed during this call.
            requests: Iterable of (start, goal) pairs of XY coordinates in metres.

        Returns:
            One route per request in input order. Unmatched or unreachable requests
            produce empty routes. An empty iterable returns an empty list.

        The batch shares one graph and builds the A* heuristic once if needed.
        Keep router options and custom cost and heuristic functions stable throughout
        the batch. Start a new call after any changes.
        """
        graph = None
        heuristic = None
        routes = []

        def match_endpoint(point):
            if self.participant is None:
                return map_.find_nearest_lane(point)
            return map_.find_nearest_lane(
                point, candidate_lane_ids=graph.lane_ids, strict_radius=True
            )

        for start, goal in requests:
            if graph is None:
                graph = self._build_graph(map_)
            start_id = match_endpoint(start)
            goal_id = match_endpoint(goal)
            route = Route(tuple(start[:2]), tuple(goal[:2]), start_id, goal_id)
            routes.append(route)
            if start_id is None or goal_id is None:
                continue
            if self.algorithm == "a_star" and heuristic is None:
                heuristic = self._build_heuristic(map_, graph)
            self._plan_on_graph(map_, graph, route, heuristic)
        return routes

    def _build_graph(self, map_: Map) -> "RoutingGraph":
        # Only route planning needs the SciPy graph and search algorithms.
        from .graph_builder import GraphBuilder

        return GraphBuilder(
            participant=self.participant,
            include_neighbors=self.include_neighbors,
            lane_change_penalty=self.lane_change_penalty,
            cost_mode=self.cost_mode,
            cost_fn=self.cost_fn,
            cost_kwargs=self.cost_kwargs,
            close_gaps=self.close_gaps,
            max_gap=self.max_gap,
            max_heading_diff_deg=self.max_heading_diff_deg,
        ).build(map_)

    @staticmethod
    def _plan_on_graph(
        map_: Map,
        routing_graph: "RoutingGraph",
        route: Route,
        heuristic: Optional[Callable[[int, int], float]],
    ) -> None:
        from .algorithm_adapter import AlgorithmAdapter

        start_lane_id, goal_lane_id = route.start_lane_id, route.goal_lane_id
        # Both directions of a two-way lane occupy the same centerline.
        # Nearest-point matching alone cannot distinguish them.
        index = routing_graph.lane_id_to_index

        def candidates(lane_id):
            opposite = (map_.lanes[lane_id].custom_tags or {}).get("opposite_lane_id")
            return (lane_id, opposite) if opposite in index else (lane_id,)

        starts, goals = candidates(start_lane_id), candidates(goal_lane_id)
        if len(starts) == 2 and goal_lane_id in starts:
            lane = map_.lanes[start_lane_id]
            if lane.project_point(route.start).s > lane.project_point(route.goal).s:
                start_lane_id = starts[1]
            starts = goals = (start_lane_id,)

        best = None
        for source in starts:
            for target in goals:
                if heuristic is None:
                    result = AlgorithmAdapter.dijkstra(routing_graph, index[source], index[target])
                else:
                    result = AlgorithmAdapter.a_star(
                        routing_graph, index[source], index[target], heuristic
                    )
                if result[0] and (best is None or result[1] < best[1]):
                    best = result
        if best is None:
            return

        path_indices, total_cost, edge_relations = best
        route.lane_ids = [routing_graph.index_to_lane_id[idx] for idx in path_indices]
        route.start_lane_id, route.goal_lane_id = route.lane_ids[0], route.lane_ids[-1]
        route.total_cost = total_cost

        centerlines = []
        for path_pos, lane_id in enumerate(route.lane_ids):
            centerline = map_.lanes[lane_id].centerline()
            centerline = (
                np.asarray(centerline.coords, dtype=float) if centerline is not None else None
            )
            centerlines.append(centerline)

            relation_type = "start"
            segment_cost = 0.0
            if path_pos > 0:
                prev_idx = path_indices[path_pos - 1]
                curr_idx = path_indices[path_pos]
                relation_type = edge_relations.get((prev_idx, curr_idx), "successor")
                segment_cost = float(routing_graph.csr_graph[prev_idx, curr_idx])

            route.segments.append(
                RouteSegment(
                    lane_id=lane_id,
                    relation_type=relation_type,
                    cost=segment_cost,
                    centerline=centerline,
                )
            )

        route.path = polyline.concatenate(centerlines)

    def _build_heuristic(self, map_: Map, routing_graph) -> Callable[[int, int], float]:
        if self.heuristic_builder is not None:
            return self.heuristic_builder(map_, routing_graph)

        centers = np.empty((len(routing_graph.lane_ids), 2))
        for lane_id, idx in routing_graph.lane_id_to_index.items():
            centerline = map_.lanes[lane_id].centerline()
            if centerline is None or centerline.is_empty:
                return lambda *_: 0.0
            centers[idx] = np.mean(np.asarray(centerline.coords)[:, :2], axis=0)

        # Edge costs can be in seconds or charge only the destination lane.
        # Scaling by the smallest cost per metre bounds the estimate on every
        # edge and, by the triangle inequality, along any route.
        edges = routing_graph.csr_graph.tocoo(copy=False)
        distances = np.linalg.norm(centers[edges.row] - centers[edges.col], axis=1)
        moving = distances > 0
        if not moving.any() or not np.isfinite(centers).all():
            return lambda *_: 0.0
        cost_per_m = np.min(edges.data[moving] / distances[moving])
        if not np.isfinite(cost_per_m) or cost_per_m <= 0:
            return lambda *_: 0.0

        def heuristic(src_idx: int, dst_idx: int) -> float:
            return float(cost_per_m * np.linalg.norm(centers[src_idx] - centers[dst_idx]))

        return heuristic
