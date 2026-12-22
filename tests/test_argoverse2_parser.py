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


def _segment(lane_id, x, y, **fields):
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


def test_variable_length_boundaries_keep_order_and_xy_samples(tmp_path):
    first = _segment(23, 0, 0)
    first["left_lane_boundary"].insert(1, {"x": 4, "y": 4, "z": 8})
    empty = _segment(1, 10, 0, left_lane_boundary=[], right_lane_boundary=[])
    last = _segment(7, 20, 0)
    last["right_lane_boundary"].insert(1, {"x": 26, "y": -1, "z": 3})

    map_ = _parse_map(tmp_path, first, empty, last)

    assert list(map_.lanes) == ["23", "1", "7"]
    assert list(map_.roadlines) == ["00000", "00001", "00002", "00003", "00004", "00005"]
    assert list(map_.lanes["23"].left_side.coords) == [(0, 3), (4, 4), (10, 3)]
    assert map_.roadlines["00002"].geometry.is_empty
    assert map_.roadlines["00003"].geometry.is_empty
    assert map_.lanes["7"].line_ids == {"left": ["00004"], "right": ["00005"]}
    assert list(map_.lanes["7"].right_side.coords) == [(20, 0), (26, -1), (30, 0)]
    assert map_.boundary == (0, 30, -1, 4)


def test_single_point_boundary_is_invalid(tmp_path):
    segment = _segment(1, 0, 0, right_lane_boundary=[{"x": 1, "y": 2}])
    with pytest.raises(GEOSException):
        _parse_map(tmp_path, segment)


def test_null_boundary_coordinate_is_invalid(tmp_path):
    segment = _segment(1, 0, 0)
    segment["left_lane_boundary"][0]["x"] = None
    with pytest.raises(TypeError):
        _parse_map(tmp_path, segment)


def test_lane_references_within_local_map(tmp_path):
    first = _segment(0, 0, 0, predecessors=[98], successors=[1, 99], left_neighbor_id=97)
    second = _segment(1, 10, 0, predecessors=[0], right_neighbor_id=96)
    map_ = _parse_map(tmp_path, first, second)

    assert map_.lanes["0"].successors == {"1"}
    assert map_.lanes["1"].predecessors == {"0"}
    assert not map_.lanes["0"].predecessors
    assert not map_.lanes["1"].successors
    for lane in map_.lanes.values():
        assert not lane.left_neighbors
        assert not lane.right_neighbors

    graph = GraphBuilder().build(map_)
    edge = (graph.lane_id_to_index["0"], graph.lane_id_to_index["1"])
    assert graph.edge_relations == {edge: "successor"}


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
    left = _segment(0, 0, 3, right_neighbor_id=1, right_lane_mark_type=from_left)
    right = _segment(1, 0, 0, left_neighbor_id=0, left_lane_mark_type=from_right)
    map_ = _parse_map(tmp_path, left, right)

    assert map_.lanes["0"].right_neighbors == {"1"}
    assert map_.lanes["1"].left_neighbors == {"0"}
    left_line = map_.roadlines[map_.lanes["0"].line_ids["right"][0]]
    right_line = map_.roadlines[map_.lanes["1"].line_ids["left"][0]]
    assert left_line.geometry.equals(right_line.geometry)
    assert left_line.subtype == right_line.subtype

    query = SemanticMapQuery(map_)
    assert query.get_lane_change_permission("0", "right") is allow_right
    assert query.get_lane_change_permission("1", "left") is allow_left

    graph = GraphBuilder().build(map_)
    i, j = graph.lane_id_to_index["0"], graph.lane_id_to_index["1"]
    assert ((i, j) in graph.edge_relations) is allow_right
    assert ((j, i) in graph.edge_relations) is allow_left
