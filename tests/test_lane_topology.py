# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for geometry-based lane topology."""

import pytest
from shapely.geometry import LineString

from tactics2d.map.element import Lane, Map

pytestmark = pytest.mark.map_element


def _lane(lane_id, left, right, **tags):
    return Lane(lane_id, LineString(left), LineString(right), custom_tags=tags)


def test_build_lane_topology_preserves_links_at_splits_and_merges():
    map_ = Map()
    entry = _lane("entry", [(0, 2), (5, 2)], [(0, 0), (5, 0)])
    upper = _lane("upper", [(5, 2), (10, 4), (15, 2)], [(5, 0), (10, 2), (15, 0)])
    lower = _lane("lower", [(5, 2), (10, 0), (15, 2)], [(5, 0), (10, -2), (15, 0)])
    exit_lane = _lane("exit", [(15, 2), (20, 2)], [(15, 0), (20, 0)])
    for lane in (exit_lane, upper, entry, lower):
        map_.add_lane(lane)

    # An explicit connection spans the gap and must survive both builds.
    entry.successors.add("exit")
    exit_lane.predecessors.add("entry")
    for _ in range(2):
        map_.build_lane_topology()
        assert entry.successors == {"upper", "lower", "exit"}
        assert exit_lane.predecessors == {"upper", "lower", "entry"}
        for branch in (upper, lower):
            assert branch.predecessors == {"entry"}
            assert branch.successors == {"exit"}


def test_neighbors_share_the_whole_directed_boundary():
    map_ = Map()
    left = _lane(0, [(0, 4), (10, 4)], [(0, 2), (10, 2)])
    right = _lane(1, [(0, 2), (5, 2), (10, 2)], [(0, 0), (10, 0)])
    partial = _lane(2, [(0, 2), (5, 2)], [(0, 0), (5, 0)])
    curved = _lane(3, [(0, 2), (5, 1), (10, 2)], [(0, 0), (10, 0)])
    reverse = _lane(4, [(10, 2), (0, 2)], [(10, 4), (0, 4)])
    for lane in (left, right, partial, curved, reverse):
        map_.add_lane(lane)

    left.right_neighbors.add(42)
    right.left_neighbors.add(43)
    map_.build_lane_topology()

    assert left.right_neighbors == {1, 42}
    assert right.left_neighbors == {0, 43}
    assert not reverse.left_neighbors
    assert not reverse.right_neighbors


def test_build_lane_topology_skips_ambiguous_connections():
    map_ = Map()
    lane = _lane("lane", [(0, 2), (10, 2)], [(0, 0), (10, 0)])
    map_.add_lane(lane)
    map_.add_lane(_lane("gap", [(10.1, 2), (20, 2)], [(10.1, 0), (20, 0)]))
    map_.add_lane(_lane("corner", [(10, 2), (20, 2)], [(10, 1), (20, 1)]))
    map_.add_lane(_lane("bridge", [(10, 2), (20, 2)], [(10, 0), (20, 0)], layer="1"))
    map_.add_lane(_lane("below", [(0, 0), (10, 0)], [(0, -2), (10, -2)], layer="-1"))
    map_.add_lane(_lane("crossed", [(10, 2), (20, 0)], [(10, 0), (20, 2)]))
    map_.add_lane(Lane("no-boundaries"))

    map_.build_lane_topology()

    assert not lane.successors
    assert not lane.right_neighbors


def test_tapered_lanes_touching_only_at_the_tip_do_not_connect():
    map_ = Map()
    closing = _lane("closing", [(0, 2), (10, 0)], [(0, 0), (10, 0)])
    opening = _lane("opening", [(10, 0), (20, 2)], [(10, 0), (20, 0)])
    map_.add_lane(closing)
    map_.add_lane(opening)

    map_.build_lane_topology()

    assert not closing.successors
    assert not opening.predecessors


def test_topology_preserves_endpoint_dimensions_and_elevation():
    map_ = Map()
    entry = _lane("entry", [(0, 2, 1), (5, 2, 1)], [(0, 0, 1), (5, 0, 1)])
    planar = _lane("planar", [(5, 2), (10, 2)], [(5, 0), (10, 0)])
    bridge = _lane("bridge", [(5, 2, 9), (10, 2, 9)], [(5, 0, 9), (10, 0, 9)])
    exit_lane = _lane("exit", [(5, 2, 1), (10, 2, 1)], [(5, 0, 1), (10, 0, 1)])
    for lane in (entry, planar, bridge, exit_lane):
        map_.add_lane(lane)
    map_.build_lane_topology()

    assert entry.successors == {"exit"}
    assert exit_lane.predecessors == {"entry"}
    assert not planar.predecessors
    assert not bridge.predecessors


def test_topology_handles_batches_without_eligible_lanes():
    map_ = Map()
    explicit = _lane("explicit", [(0, 2), (5, 2)], [(0, 0), (5, 0)], explicit_topology=True)
    map_.add_lane(explicit)
    map_.build_lane_topology()

    collapsed = _lane("collapsed", [(5, 2), (5, 2)], [(5, 0), (10, 0)])
    map_.add_lane(collapsed)
    map_.build_lane_topology()
    assert not collapsed.predecessors
    assert not explicit.successors
