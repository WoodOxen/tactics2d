# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for Argoverse 2 lane topology."""

import json

import pytest
from shapely.errors import GEOSException

from tactics2d.dataset_parser import Argoverse2Parser
from tactics2d.map.query import SemanticMapQuery
from tactics2d.routing.graph_builder import GraphBuilder

pytestmark = pytest.mark.dataset_parser


def _segment(lane_id, *, x=0, y=0, **fields):
    """Build an eastbound lane with its right boundary at y."""
    return {
        "id": lane_id,
        "lane_type": "VEHICLE",
        "is_intersection": False,
        "left_lane_boundary": [{"x": x, "y": y + 3}, {"x": x + 10, "y": y + 3}],
        "right_lane_boundary": [{"x": x, "y": y}, {"x": x + 10, "y": y}],
        "left_lane_mark_type": "SOLID_WHITE",
        "right_lane_mark_type": "SOLID_WHITE",
        "predecessors": [],
        "successors": [],
        "left_neighbor_id": None,
        "right_neighbor_id": None,
        **fields,
    }


def _parse_map(tmp_path, *segments):
    path = tmp_path / "map.json"
    data = {"lane_segments": {str(segment["id"]): segment for segment in segments}}
    path.write_text(json.dumps(data), encoding="utf-8")
    return Argoverse2Parser().parse_map(path.name, tmp_path)


def test_boundary_samples_and_lane_references_stay_aligned(tmp_path):
    first = _segment(0, predecessors=[98], successors=[7, 99], left_neighbor_id=97)
    first["left_lane_boundary"].insert(1, {"x": 4, "y": 4, "z": 8})
    empty = _segment(23, left_lane_boundary=[], right_lane_boundary=[])
    last = _segment(7, x=10, predecessors=[0], right_neighbor_id=96)
    last["right_lane_boundary"].insert(1, {"x": 16, "y": -1, "z": 3})
    map_ = _parse_map(tmp_path, first, empty, last)

    assert list(map_.lanes) == ["0", "23", "7"]
    assert list(map_.roadlines) == [f"{i:05d}" for i in range(6)]
    start, end = map_.lanes["0"], map_.lanes["7"]
    assert list(start.left_side.coords) == [(0, 3), (4, 4), (10, 3)]
    assert all(map_.roadlines[key].geometry.is_empty for key in ("00002", "00003"))
    assert end.line_ids == {"left": ["00004"], "right": ["00005"]}
    assert list(end.right_side.coords) == [(10, 0), (16, -1), (20, 0)]
    assert map_.boundary == (0, 20, -1, 4)

    # Discard references outside the local map but retain the link to lane zero.
    assert start.successors == {"7"}
    assert end.predecessors == {"0"}
    assert not start.predecessors and not end.successors
    assert not any(lane.left_neighbors or lane.right_neighbors for lane in map_.lanes.values())
    graph = GraphBuilder().build(map_)
    ids = graph.lane_id_to_index
    assert graph.edge_relations == {(ids["0"], ids["7"]): "successor"}


@pytest.mark.parametrize(
    "boundary, error",
    [([{"x": 1, "y": 2}], GEOSException), ([{"x": None, "y": 2}, {"x": 1, "y": 2}], TypeError)],
)
def test_invalid_boundary(tmp_path, boundary, error):
    with pytest.raises(error):
        _parse_map(tmp_path, _segment(1, right_lane_boundary=boundary))


@pytest.mark.parametrize(
    "from_left, from_right, allow_right, allow_left",
    [
        ("SOLID_WHITE", "SOLID_WHITE", False, False),
        ("DASHED_WHITE", "DASHED_WHITE", True, True),
        ("SOLID_DASH_WHITE", "DASH_SOLID_WHITE", False, True),
        ("DASH_SOLID_WHITE", "SOLID_DASH_WHITE", True, False),
        ("SOLID_DASH_YELLOW", "DASH_SOLID_YELLOW", False, True),
        ("DASH_SOLID_YELLOW", "SOLID_DASH_YELLOW", True, False),
        ("NONE", "NONE", True, True),
        ("UNKNOWN", "UNKNOWN", True, True),
    ],
)
def test_shared_boundary_permissions(tmp_path, from_left, from_right, allow_right, allow_left):
    left = _segment(0, y=3, right_neighbor_id=1, right_lane_mark_type=from_left)
    right = _segment(1, left_neighbor_id=0, left_lane_mark_type=from_right)
    map_ = _parse_map(tmp_path, left, right)

    left, right = map_.lanes["0"], map_.lanes["1"]
    assert left.right_neighbors == {"1"}
    assert right.left_neighbors == {"0"}
    left_line = map_.roadlines[left.line_ids["right"][0]]
    right_line = map_.roadlines[right.line_ids["left"][0]]
    assert left_line.geometry.equals(right_line.geometry)
    assert left_line.subtype == right_line.subtype

    query = SemanticMapQuery(map_)
    assert query.get_lane_change_permission("0", "right") is allow_right
    assert query.get_lane_change_permission("1", "left") is allow_left

    graph = GraphBuilder().build(map_)
    i, j = graph.lane_id_to_index["0"], graph.lane_id_to_index["1"]
    assert ((i, j) in graph.edge_relations) is allow_right
    assert ((j, i) in graph.edge_relations) is allow_left
