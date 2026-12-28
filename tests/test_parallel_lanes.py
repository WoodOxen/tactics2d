# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Test lane ordering on a two-way ramp approach."""

from tactics2d.map.generator import ExitRamp


def test_urban_ramp_preserves_lane_order_and_split_markings():
    draft = ExitRamp(main_road_type="urban", backward_lane_count=3).build(
        [0, 0], 0, [230, 0], 0, [195, -36], -0.4, main_lane_count=3
    )
    groups = draft.interface("backward_in").lane_groups
    assert groups == draft.interface("backward_out").lane_groups
    inner, middle, outer = (draft.lanes[lane_id] for (lane_id,) in groups)
    assert [lane.custom_tags["lane_index"] for lane in (inner, middle, outer)] == [0, 1, 2]
    assert middle.left_neighbors == {outer.id_}
    assert middle.right_neighbors == {inner.id_}
    assert outer.right_neighbors == inner.left_neighbors == {middle.id_}
    assert inner.centerline().coords[0][0] > inner.centerline().coords[-1][0]

    forward = draft.interface("main_in").lane_groups
    assert draft.lanes[forward[0][0]].line_ids["left"] == inner.line_ids["left"]
    split = draft.lanes[forward[-1][0]].line_ids["right"]
    assert len(split) == 2
    assert set(split) <= draft.roadlines.keys()
