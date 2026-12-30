# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Build lane-level routing graphs from map data."""

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple, Union

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from tactics2d.map.element import Map
from tactics2d.map.element.lane import _lane_id_key, _lane_level, link_lanes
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
    """Infer same-level forward links within a gap in metres and a heading tolerance in degrees.

    Explicit networks and lateral neighbors are excluded. As a batch size
    safeguard, no links are inferred for more than 2000 eligible lanes.
    """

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
        # A repeated endpoint has no heading. atan2(0, 0) would point east.
        tangents = tangents[np.any(tangents != 0, axis=1)]
        if not len(tangents):
            continue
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
    ids, starts, ends, entry, exit_ = zip(*valid)
    starts, ends = np.asarray(starts), np.asarray(ends)
    # A missing endpoint only excludes pairs that use that end of the lane.
    first = np.flatnonzero(np.isfinite(starts).all(axis=1))
    last = np.flatnonzero(np.isfinite(ends).all(axis=1))
    if not first.size or not last.size:
        return []
    # Include roundoff at the threshold, then apply the original distance test.
    candidates = cKDTree(starts[first]).query_ball_point(
        ends[last], np.nextafter(max_gap, np.inf), return_sorted=True
    )
    source = np.repeat(last, list(map(len, candidates)))
    target = first[np.concatenate(candidates).astype(np.intp, copy=False)]
    diff = np.asarray(exit_)[source] - np.asarray(entry)[target]
    aligned = np.abs(np.arctan2(np.sin(diff), np.cos(diff))) <= np.radians(max_heading_diff_deg)
    close = np.linalg.norm(ends[source] - starts[target], axis=1) <= max_gap
    keep = (source != target) & aligned & close
    links = []
    for i, j in zip(source[keep], target[keep]):
        lane, other = map_.lanes[ids[i]], map_.lanes[ids[j]]
        if ids[j] in lane.successors or _lane_level(lane) != _lane_level(other):
            continue
        # A short parallel lane may satisfy both geometric thresholds. Calling
        # it a successor would let routing bypass the lane-change markings.
        if ids[j] in lane.left_neighbors or ids[j] in lane.right_neighbors:
            continue
        if ids[i] in other.left_neighbors or ids[i] in other.right_neighbors:
            continue
        links.append((ids[i], ids[j]))
    return links


def augment_lane_successors(
    map_: Map, max_gap: float = 2.5, max_heading_diff_deg: float = 45.0
) -> Map:
    """Add reciprocal successor and predecessor links to a map in place."""

    for source_id, target_id in geometric_successor_links(map_, max_gap, max_heading_diff_deg):
        link_lanes(map_.lanes[source_id], map_.lanes[target_id])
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
        lane_ids = sorted(query.passable_lane_ids(self.participant), key=_lane_id_key)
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
        # As with scalar assignment, the last relation wins, including a zero
        # that removes a previous edge. COO construction would sum duplicates.
        weights = {(src, dst): cost for src, edges in adjacency.items() for dst, cost, _ in edges}
        if not weights:
            return csr_matrix((n_nodes, n_nodes), dtype=np.float64)
        rows, cols = zip(*weights)
        matrix = csr_matrix(
            (list(weights.values()), (rows, cols)), shape=(n_nodes, n_nodes), dtype=np.float64
        )
        matrix.eliminate_zeros()
        return matrix
