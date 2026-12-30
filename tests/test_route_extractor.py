# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for the lane-route extractor."""

import numpy as np
import pytest
from shapely.geometry import LineString

from tactics2d.map.element import Lane, Map
from tactics2d.participant.element import Vehicle
from tactics2d.participant.trajectory import State, Trajectory
from tactics2d.routing import (
    extract_all_lane_sequences,
    extract_lane_sequence,
    match_lane_for_state,
)

HALF_WIDTH = 1.75
UP = np.pi / 2


def _lane(lane_id, x, y_start, y_end):
    """Build a lane around ``x`` whose centerline runs from ``y_start`` to ``y_end``."""
    return Lane(
        id_=lane_id,
        left_side=LineString([(x + HALF_WIDTH, y_start), (x + HALF_WIDTH, y_end)]),
        right_side=LineString([(x - HALF_WIDTH, y_start), (x - HALF_WIDTH, y_end)]),
        centerline=LineString([(x, y_start), (x, y_end)]),
    )


def _corridor_map():
    """Lane A feeding into lane B, both running along +y at x = 0."""
    map_ = Map(name="corridor")
    map_.add_lane(_lane("A", 0.0, 0.0, 50.0))
    map_.add_lane(_lane("B", 0.0, 50.0, 100.0))
    map_.lanes["A"].successors = {"B"}
    map_.lanes["B"].predecessors = {"A"}
    return map_


def _two_way_map():
    """Two lanes on the same centerline, driving in opposite directions."""
    map_ = Map(name="two_way")
    map_.add_lane(_lane("up", 0.0, 0.0, 50.0))
    reversed_lane = _lane("down", 0.0, 0.0, 50.0)
    reversed_lane.set_centerline(LineString([(0.0, 50.0), (0.0, 0.0)]))
    map_.add_lane(reversed_lane)
    return map_


def _vehicle(agent_id, frames, x=0.0, y=0.0, heading=UP, speed=20.0):
    """Build a vehicle driving straight at ``speed`` over ``frames``.

    Frames are milliseconds, so frame ``100 * i`` sits ``speed * 0.1 * i`` meters along.
    """
    trajectory = Trajectory(id_=agent_id, fps=10, stable_freq=True)
    for frame in frames:
        traveled = speed * frame / 1000.0
        trajectory.add_state(
            State(
                frame=frame,
                x=x + traveled * np.cos(heading),
                y=y + traveled * np.sin(heading),
                heading=heading,
                vx=speed * np.cos(heading),
                vy=speed * np.sin(heading),
            )
        )
    return Vehicle(agent_id, "vehicle", trajectory=trajectory, length=4.5, width=1.8)


def _corridor_vehicle(agent_id=0):
    """A vehicle crossing from lane A into lane B over 51 frames."""
    return _vehicle(agent_id, range(0, 5100, 100))


def _visiting_vehicle(positions):
    """Build a track of visits to lanes A and B at 10 Hz."""
    trajectory = Trajectory(id_=0, fps=10)
    for i, y in enumerate(positions):
        trajectory.add_state(State(frame=100 * i, x=0.0, y=y, heading=UP))
    return Vehicle(0, trajectory=trajectory)


@pytest.mark.smoke
@pytest.mark.map_element
def test_match_lane_breaks_exact_ties_by_map_order():
    map_ = Map()
    for lane_id in (7, 0, "last"):
        map_.add_lane(_lane(lane_id, 0.0, 0.0, 50.0))

    pose = (0.0, 10.0, UP)
    assert map_.match_lane(*pose) == 7
    assert map_.match_lane(*pose, candidate_lane_ids=["last", 0]) == 0
    assert map_.match_lane(*pose, preferred_lane_ids=[0], off_route_penalty=0.01) == 0


def test_match_lane_requires_a_nonempty_map():
    """An absent or empty map has nothing to match against."""
    assert match_lane_for_state(None, 0.0, 0.0, UP) is None
    assert match_lane_for_state(Map(name="empty"), 0.0, 0.0, UP) is None


@pytest.mark.parametrize(
    "x, y, options, expected",
    [
        pytest.param(0, 10, {}, "A", id="first-lane"),
        pytest.param(0, 60, {}, "B", id="second-lane"),
        pytest.param(8, 10, {}, None, id="outside-radius"),
        pytest.param(8, 10, {"lane_match_radius": 10.0}, "A", id="larger-radius"),
    ],
)
def test_match_lane_near_position(x, y, options, expected):
    assert match_lane_for_state(_corridor_map(), x, y, UP, **options) == expected


def test_match_lane_uses_heading_on_shared_centerline():
    map_ = _two_way_map()

    assert match_lane_for_state(map_, 0.0, 10.0, UP) == "up"
    assert match_lane_for_state(map_, 0.0, 10.0, -UP) == "down"


@pytest.mark.parametrize(
    "tags, expected",
    [
        pytest.param({"centerline": np.array([[0.0, 0.0], [0.0, 50.0]])}, "C", id="centerline"),
        pytest.param(None, None, id="empty"),
    ],
)
def test_match_lane_without_boundaries(tags, expected):
    map_ = Map()
    map_.add_lane(Lane("C", custom_tags=tags))

    assert map_.lanes["C"].geometry is None
    assert match_lane_for_state(map_, 0.0, 10.0, UP) == expected


@pytest.mark.parametrize("collapsed", [False, True], ids=["no-centerline", "zero-length"])
@pytest.mark.parametrize("offset, expected", [(1.5, "parallel"), (2.0, "ring")])
def test_match_lane_by_distance_without_projection(collapsed, offset, expected):
    map_ = Map()
    lane = _lane("ring", 0.0, 0.0, 50.0)
    if collapsed:
        lane.set_centerline(LineString([(0.0, 0.0), (0.0, 0.0)]))
    else:
        lane = Lane("ring", geometry=lane.geometry)
        assert lane.centerline() is None
    map_.add_lane(lane)
    map_.add_lane(_lane("parallel", offset, 0.0, 50.0))

    # The ring is 1.75 m away. With no projection its score has no heading penalty.
    assert lane.project_point((0.0, 10.0)) is None
    assert match_lane_for_state(map_, 0.0, 10.0, UP) == expected


def test_match_lane_skips_unusable_successors():
    map_ = _corridor_map()
    map_.add_lane(Lane("empty"))
    map_.lanes["A"].successors.update({"ghost", "empty"})

    assert match_lane_for_state(map_, 0.0, 10.0, UP) == "A"


@pytest.mark.parametrize(
    "options, expected",
    [
        pytest.param({}, ["A", "B"], id="full-track"),
        # A is held for 26 frames and B for 25.
        pytest.param({"min_dwell_frames": 25}, ["A", "B"], id="both-qualify"),
        pytest.param({"min_dwell_frames": 26}, ["A"], id="only-first-qualifies"),
        pytest.param({"min_dwell_frames": 30}, [], id="short-visits"),
        pytest.param({"min_dwell_frames": 1000}, [], id="short-track"),
        pytest.param({"start_frame": 3000}, ["B"], id="late-start"),
        pytest.param({"end_frame": 2400}, ["A"], id="early-end"),
        pytest.param({"end_frame": 0}, [], id="one-frame"),
    ],
)
def test_lane_sequence_filters_visits(options, expected):
    assert extract_lane_sequence(_corridor_vehicle(), _corridor_map(), **options) == expected


@pytest.mark.smoke
def test_reference_frame_selects_current_visit():
    map_ = _corridor_map()
    vehicle = _visiting_vehicle([10.0] * 5 + [70.0] * 5 + [10.0] * 5)
    assert extract_lane_sequence(vehicle, map_) == ["A", "B", "A"]
    # Keep the entire dwell count even at the last observation on a lane.
    assert extract_all_lane_sequences({0: vehicle}, map_, 900) == {0: ("B", "A")}
    assert extract_all_lane_sequences({0: vehicle}, map_, 1000) == {0: ("A",)}
    assert extract_all_lane_sequences({0: vehicle}, map_, 1400) == {0: ("A",)}


@pytest.mark.parametrize(
    "reference, window, expected",
    [
        pytest.param(300, {}, ("A", "B", "A"), id="unmatched-gap"),
        pytest.param(400, {}, ("B", "A"), id="dwell-across-gap"),
        pytest.param(500, {}, ("A",), id="dwell-after-reference"),
        pytest.param(500, {"start_frame": 200, "end_frame": 500}, ("B",), id="clipped-visit"),
        pytest.param(700, {}, ("A", "B", "A"), id="short-visit"),
        pytest.param(800, {}, ("A", "B", "A"), id="unmatched-end"),
    ],
)
def test_reference_frame_with_short_visits(reference, window, expected):
    # At 10 Hz the two matches on B straddle an unmatched sample at 300 ms.
    vehicle = _visiting_vehicle([10, 10, 70, 150, 70, 10, 10, 70, 150])
    sequences = extract_all_lane_sequences(
        {0: vehicle}, _corridor_map(), reference, min_dwell_frames=2, **window
    )
    assert sequences == {0: expected}


def test_lane_sequences_for_eligible_vehicles():
    map_ = _corridor_map()
    absent = _vehicle(2, range(600, 1600, 100))
    off_map = _vehicle(3, range(0, 5100, 100), x=500.0)
    participants = {0: _corridor_vehicle(), 1: object(), 2: absent, 3: off_map}

    assert extract_all_lane_sequences(participants, map_, 0) == {0: ("A", "B")}
    assert extract_all_lane_sequences(participants, map_, 4000) == {0: ("B",)}
    assert extract_all_lane_sequences(participants, map_, 4000, agent_ids=[]) == {}
