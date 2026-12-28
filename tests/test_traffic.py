# Copyright (C) 2024, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for traffic."""

from shapely.geometry import LinearRing, box

from tactics2d.map.element import Lane
from tactics2d.traffic.event_detection import NoAction, OffLane


def test_no_action_reset_discards_the_previous_episode_pose():
    detector = NoAction(max_step=1)
    pose = box(0, 0, 2, 4)
    for _ in range(2):
        assert not detector.update(pose)
        assert not detector.update(pose)
        assert detector.update(pose)
        detector.reset()
        assert detector.last_pose is None
        assert detector.cnt_no_action == 0


def test_off_lane_checks_the_whole_footprint_across_tiles():
    detector = OffLane()
    left = Lane("left", geometry=box(0, 0, 5, 4).exterior)
    right = Lane("right", geometry=box(5, 0, 10, 4).exterior)
    detector.reset({"left": left, "right": right})

    assert not detector.update(box(1, 1, 2, 2).exterior)
    assert not detector.update(box(4, 0, 6, 2))  # Shared seam and outer edge.
    assert detector.update(box(4, -0.1, 6, 2))
    assert detector.update(box(11, 1, 12, 2))

    detector.reset({"left": left, "unmapped": Lane("unmapped")})
    assert detector.update(box(4, 0, 6, 2))
    detector.reset({})
    assert not detector.update(box(4, 0, 6, 2))


def test_off_lane_preserves_both_parts_of_a_crossing_tile():
    """Sharp bends can produce a self-crossing lane outline."""
    outline = LinearRing([(0, 0), (4, 4), (0, 4), (4, 0)])
    detector = OffLane()
    detector.reset({"turn": Lane("turn", geometry=outline)})
    assert not detector.update(box(1.5, 0.5, 2.5, 1))
    assert not detector.update(box(1.5, 3, 2.5, 3.5))
    assert detector.update(box(0, 1.5, 1, 2.5))
