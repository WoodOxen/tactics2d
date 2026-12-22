# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Build lane-level routing graphs from map data."""

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple, Union

import numpy as np
from scipy.sparse import csr_matrix, lil_matrix

from tactics2d.map.element import Map
from tactics2d.map.query import SemanticMapQuery

from .cost_builder import RoutingCostFunction, build_cost_function

_MAX_GAP_SCAN_LANES = 2000


def geometric_successor_links(
    map_: Map,
    max_gap: float = 2.5,
    max_heading_diff_deg: float = 45.0,
    *,
    lane_ids: Optional[Iterable[Union[str, int]]] = None,
) -> List[Tuple[Union[str, int], Union[str, int]]]:
    """Infer links among selected lanes without overriding explicit network topology."""

    valid = []
    if lane_ids is None:
        lane_ids = map_.lanes
    for lane_id in lane_ids:
        lane = map_.lanes[lane_id]
        if (lane.custom_tags or {}).get("explicit_topology"):
            continue
        centerline = lane.centerline()
        if centerline is None or len(centerline.coords) < 2:
            continue
        points = np.asarray(centerline.coords, dtype=float)
        tangents = points[1:] - points[:-1]
        valid.append(
            (
                lane_id,
                points[0],
                points[-1],
                np.arctan2(tangents[0][1], tangents[0][0]),
                np.arctan2(tangents[-1][1], tangents[-1][0]),
            )
        )
    if len(valid) > _MAX_GAP_SCAN_LANES or len(valid) < 2:
        return []
    ids = [item[0] for item in valid]
    starts = np.asarray([item[1] for item in valid])
    ends = np.asarray([item[2] for item in valid])
    distance = np.linalg.norm(ends[:, None, :] - starts[None, :, :], axis=2)
    diff = (
        np.asarray([item[4] for item in valid])[:, None]
        - np.asarray([item[3] for item in valid])[None, :]
    )
    aligned = np.abs(np.arctan2(np.sin(diff), np.cos(diff))) <= np.radians(max_heading_diff_deg)
    close = distance <= max_gap
    np.fill_diagonal(close, False)
    links = []
    for source, source_id in enumerate(ids):
        for target in np.nonzero(close[source] & aligned[source])[0]:
            target_id = ids[target]
            if target_id not in map_.lanes[source_id].successors:
                links.append((source_id, target_id))
    return links


def augment_lane_successors(
    map_: Map, max_gap: float = 2.5, max_heading_diff_deg: float = 45.0
) -> Map:
    """Add geometrically inferred successor links to a map in place."""

    for source_id, target_id in geometric_successor_links(map_, max_gap, max_heading_diff_deg):
        map_.lanes[source_id].successors.add(target_id)
    return map_


@dataclass
class RoutingGraph:
    """A lightweight directed routing graph."""

    lane_ids: List[Union[str, int]]
    lane_id_to_index: Dict[Union[str, int], int]
    index_to_lane_id: Dict[int, Union[str, int]]
    adjacency: Dict[int, List[Tuple[int, float, str]]]
    edge_relations: Dict[Tuple[int, int], str]
    csr_graph: csr_matrix


class GraphBuilder:
    """Build a routing graph for the requested participant, or all lanes by default."""

    def __init__(
        self,
        include_neighbors: bool = True,
        lane_change_penalty: float = 0.0,
        cost_mode: str = "distance",
        cost_fn: Optional[RoutingCostFunction] = None,
        cost_kwargs: Optional[Dict[str, float]] = None,
        close_gaps: bool = False,
        max_gap: float = 2.5,
        max_heading_diff_deg: float = 45.0,
        participant: Optional[str] = None,
    ):
        self.participant = participant
        self.include_neighbors = include_neighbors
        self.lane_change_penalty = lane_change_penalty
        self.cost_mode = cost_mode
        self.close_gaps = close_gaps
        self.max_gap = max_gap
        self.max_heading_diff_deg = max_heading_diff_deg
        self.cost_kwargs = dict(cost_kwargs or {})
        if cost_fn is not None:
            self.cost_fn = cost_fn
        else:
            resolved_cost_kwargs = dict(self.cost_kwargs)
            if cost_mode in {"distance", "time"}:
                resolved_cost_kwargs.setdefault("lane_change_penalty", lane_change_penalty)
            elif cost_mode in {"lanelet2_distance", "lanelet2_time"}:
                resolved_cost_kwargs.setdefault("lane_change_cost", lane_change_penalty)
            elif cost_mode in {"apollo_inspired", "apollo_like"}:
                resolved_cost_kwargs.setdefault("change_penalty", lane_change_penalty)
            self.cost_fn = build_cost_function(
                cost_mode=cost_mode, cost_fn=None, **resolved_cost_kwargs
            )

    def build(self, map_: Map) -> RoutingGraph:
        query = SemanticMapQuery(map_)
        lane_ids = sorted(query.passable_lane_ids(self.participant))
        lane_id_to_index = {lane_id: idx for idx, lane_id in enumerate(lane_ids)}
        index_to_lane_id = {idx: lane_id for lane_id, idx in lane_id_to_index.items()}
        adjacency: Dict[int, List[Tuple[int, float, str]]] = {
            lane_id_to_index[lane_id]: [] for lane_id in lane_ids
        }
        edge_relations: Dict[Tuple[int, int], str] = {}

        def add_edge(src_id, dst_id, relation):
            src_idx = lane_id_to_index[src_id]
            dst_idx = lane_id_to_index[dst_id]
            cost = self.cost_fn(map_, map_.lanes[src_id], map_.lanes[dst_id], relation)
            adjacency[src_idx].append((dst_idx, cost, relation))
            edge_relations[src_idx, dst_idx] = relation

        if self.close_gaps:
            for src_id, dst_id in geometric_successor_links(
                map_, self.max_gap, self.max_heading_diff_deg, lane_ids=lane_ids
            ):
                # A lateral neighbor must still pass the lane-change check.
                source = map_.lanes[src_id]
                if dst_id not in source.left_neighbors and dst_id not in source.right_neighbors:
                    add_edge(src_id, dst_id, "successor")

        for lane_id in lane_ids:
            for successor_id in query.get_passable_successors(lane_id, self.participant):
                add_edge(lane_id, successor_id, "successor")

            if not self.include_neighbors:
                continue
            for side in ("left", "right"):
                for neighbor_id in query.get_passable_neighbors(lane_id, side, self.participant):
                    add_edge(lane_id, neighbor_id, "neighbor")

        csr_graph = self._to_csr_matrix(len(lane_ids), adjacency)

        return RoutingGraph(
            lane_ids=lane_ids,
            lane_id_to_index=lane_id_to_index,
            index_to_lane_id=index_to_lane_id,
            adjacency=adjacency,
            edge_relations=edge_relations,
            csr_graph=csr_graph,
        )

    @staticmethod
    def _to_csr_matrix(
        n_nodes: int, adjacency: Dict[int, List[Tuple[int, float, str]]]
    ) -> csr_matrix:
        matrix = lil_matrix((n_nodes, n_nodes), dtype=np.float64)

        for src_idx, edges in adjacency.items():
            for dst_idx, cost, _ in edges:
                matrix[src_idx, dst_idx] = cost

        return csr_matrix(matrix)
