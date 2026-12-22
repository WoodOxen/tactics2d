# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for geometry-based lane topology."""

import pytest
from shapely.geometry import LineString

from tactics2d.map.element import Lane, Map

pytestmark = pytest.mark.map_element


def _lane(lane_id, left, right, **tags):
    return Lane(lane_id, LineString(left), LineString(right), custom_tags=tags)


def _build(*lanes):
    map_ = Map()
    for lane in lanes:
        map_.add_lane(lane)
    map_.build_lane_topology()
    return map_


def test_repeated_builds_preserve_links_at_splits_and_merges():
    entry = _lane("entry", [(0, 2), (5, 2)], [(0, 0), (5, 0)])
    upper = _lane("upper", [(5, 2), (10, 4), (15, 2)], [(5, 0), (10, 2), (15, 0)])
    lower = _lane("lower", [(5, 2), (10, 0), (15, 2)], [(5, 0), (10, -2), (15, 0)])
    exit_lane = _lane("exit", [(15, 2), (20, 2)], [(15, 0), (20, 0)])
    entry.successors.add("exit")
    exit_lane.predecessors.add("entry")

    map_ = _build(exit_lane, upper, entry, lower)
    map_.build_lane_topology()
    assert entry.successors == {"upper", "lower", "exit"}
    assert exit_lane.predecessors == {"upper", "lower", "entry"}
    for branch in (upper, lower):
        assert branch.predecessors == {"entry"}
        assert branch.successors == {"exit"}


def test_neighbors_share_the_whole_directed_boundary():
    left = _lane(0, [(0, 4), (10, 4)], [(0, 2), (10, 2)])
    right = _lane(1, [(0, 2), (5, 2), (10, 2)], [(0, 0), (10, 0)])
    reverse = _lane(4, [(10, 2), (0, 2)], [(10, 4), (0, 4)])
    left.right_neighbors.add(42)
    right.left_neighbors.add(43)
    _build(
        left,
        right,
        reverse,
        _lane("partial", [(0, 2), (5, 2)], [(0, 0), (5, 0)]),
        _lane("curved", [(0, 2), (5, 1), (10, 2)], [(0, 0), (10, 0)]),
        _lane("below", [(0, 2), (10, 2)], [(0, 0), (10, 0)], layer="-1"),
    )
    assert left.right_neighbors == {1, 42}
    assert right.left_neighbors == {0, 43}
    assert not reverse.left_neighbors
    assert not reverse.right_neighbors


@pytest.mark.parametrize(
    "candidate",
    [
        _lane("gap", [(10.1, 2), (20, 2)], [(10.1, 0), (20, 0)]),
        _lane("corner", [(10, 2), (20, 2)], [(10, 1), (20, 1)]),
        _lane("bridge", [(10, 2), (20, 2)], [(10, 0), (20, 0)], layer="1"),
        _lane("crossed", [(10, 2), (20, 0)], [(10, 0), (20, 2)]),
        _lane("explicit", [(10, 2), (20, 2)], [(10, 0), (20, 0)], explicit_topology=True),
        _lane("collapsed", [(10, 2), (10, 2)], [(10, 0), (20, 0)]),
        Lane("no-boundaries"),
    ],
    ids=lambda lane: lane.id_,
)
def test_ineligible_lanes_do_not_create_connections(candidate):
    entry = _lane("entry", [(0, 2), (10, 2)], [(0, 0), (10, 0)])
    map_ = _build(candidate)
    map_.add_lane(entry)
    map_.build_lane_topology()
    assert not entry.successors
    assert not candidate.predecessors


def test_tapered_lanes_touching_only_at_the_tip_do_not_connect():
    closing = _lane("closing", [(0, 2), (10, 0)], [(0, 0), (10, 0)])
    opening = _lane("opening", [(10, 0), (20, 2)], [(10, 0), (20, 0)])
    _build(closing, opening)
    assert not closing.successors
    assert not opening.predecessors


def test_endpoint_dimensions_and_elevation_must_match():
    entry = _lane("entry", [(0, 2, 1), (5, 2, 1)], [(0, 0, 1), (5, 0, 1)])
    planar = _lane("planar", [(5, 2), (10, 2)], [(5, 0), (10, 0)])
    bridge = _lane("bridge", [(5, 2, 9), (10, 2, 9)], [(5, 0, 9), (10, 0, 9)])
    exit_lane = _lane("exit", [(5, 2, 1), (10, 2, 1)], [(5, 0, 1), (10, 0, 1)])
    _build(entry, planar, bridge, exit_lane)
    assert entry.successors == {"exit"}
    assert exit_lane.predecessors == {"entry"}
    assert not planar.predecessors
    assert not bridge.predecessors
