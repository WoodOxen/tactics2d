# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Adapters for reusing search algorithms on routing graphs."""

from typing import Callable, Dict, List, Tuple

from tactics2d.search import AStar, Dijkstra

from .graph_builder import RoutingGraph


class AlgorithmAdapter:
    """Adapt a routing graph to shortest-path search."""

    @staticmethod
    def dijkstra(
        graph: RoutingGraph, start_idx: int, goal_idx: int
    ) -> Tuple[List[int], float, Dict[Tuple[int, int], str]]:
        result = Dijkstra.plan_graph(start_idx, goal_idx, graph.csr_graph)
        path = result.path.tolist()
        return path, result.total_cost, AlgorithmAdapter._collect_edge_relations(graph, path)

    @staticmethod
    def a_star(
        graph: RoutingGraph,
        start_idx: int,
        goal_idx: int,
        heuristic_fn: Callable[[int, int], float],
    ) -> Tuple[List[int], float, Dict[Tuple[int, int], str]]:
        result = AStar.plan_graph(
            start_idx=start_idx,
            target_idx=goal_idx,
            graph=graph.csr_graph,
            heuristic_fn=heuristic_fn,
        )
        path = result.path.tolist()
        return path, result.total_cost, AlgorithmAdapter._collect_edge_relations(graph, path)

    @staticmethod
    def _collect_edge_relations(graph: RoutingGraph, path: List[int]) -> Dict[Tuple[int, int], str]:
        # The relation table and the search matrix both keep the last edge
        # for each pair, even when the pair has several possible relations.
        return {edge: graph.edge_relations[edge] for edge in zip(path, path[1:])}
