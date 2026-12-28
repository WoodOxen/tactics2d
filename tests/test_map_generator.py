# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for map generators."""

import numpy as np
import pytest
from shapely.geometry import LineString, box

from tactics2d.map import DraftMap
from tactics2d.map.element import Lane, Map
from tactics2d.map.generator import (
    EntranceRamp,
    ExitRamp,
    Fork,
    Intersection,
    Merge,
    Road,
    RoadTransition,
    Roundabout,
    attach_lanes_to_interface,
)
from tactics2d.map.generator.road_segment.interface import (
    align_lane_end,
    clip_lane_to_adjacent,
    fit_approach_reference,
    interface_boundary_points,
    interface_slots,
)
from tactics2d.map.generator.road_segment.intersection.layout import (
    build_arm_section,
    try_build_intersection_on_references,
)
from tactics2d.map.generator.road_segment.transition import TransitionSearchError
from tactics2d.map.validation import inspect_lane_geometry, inspect_map_connections


@pytest.mark.parametrize("prefix_m", [0.0, 100.0])
def test_retained_repair_checks_curvature_in_local_stations(prefix_m):
    from tactics2d.map.generator.road_segment.boundary import build_road_boundaries

    reference = np.array(
        [
            [0.0, 0.0],
            [0.9087523624347169, 1.1630896992753286],
            [1.72638149928597, 5.0045468129435005],
            [7.548218637540625, 1.7358252771685327],
            [8.73612618122211, -1.4288424340282777],
        ]
    )
    if prefix_m:
        reference = np.vstack([[-prefix_m, 0.0], reference])
    # An excluded straight prefix must not hide curvature in repair candidates.
    with pytest.raises(RuntimeError, match="cannot preserve its planned interfaces"):
        build_road_boundaries(
            reference, 1, 1, retained_interval=(prefix_m, LineString(reference).length)
        )


def test_retained_road_repair_preserves_interior_bends():
    import json
    from pathlib import Path

    from shapely.geometry import Polygon
    from shapely.ops import substring

    from tactics2d.map.generator.road_segment.boundary import build_road_boundaries

    data = json.loads((Path(__file__).parent / "fixtures/retained_road_interface.json").read_text())
    original = LineString(data["reference"])
    retained = substring(original, *data["interval"])
    points, boundaries, strategy = build_road_boundaries(
        np.asarray(data["reference"]), *data["counts"], retained_interval=data["interval"]
    )
    assert strategy == "retained_simplify_0.25m"
    assert LineString(points).is_simple
    assert retained.hausdorff_distance(LineString(points)) <= 2.0
    np.testing.assert_allclose(points[[0, -1]], np.asarray(retained.coords)[[0, -1]], atol=1e-9)
    for end in (False, True):
        expected = np.diff(np.asarray(retained.coords), axis=0)[-1 if end else 0]
        actual = np.diff(points, axis=0)[-1 if end else 0]
        np.testing.assert_allclose(
            actual / np.linalg.norm(actual), expected / np.linalg.norm(expected), atol=1e-9
        )
    for left, right in zip(boundaries, boundaries[1:]):
        polygon = Polygon(np.vstack((left, right[::-1])))
        assert polygon.is_valid and polygon.area > 1e-6


def test_retained_interval_clamps_roundoff_but_rejects_real_overflow():
    from tactics2d.map.generator.road_segment.boundary import build_road_boundaries

    reference = np.array([[0.0, 0.0], [22.797696782128558, 0.0]])
    length = reference[-1, 0]
    points, _, _ = build_road_boundaries(
        reference, 1, 1, retained_interval=(length - 2.0, length + 1.2e-13)
    )
    np.testing.assert_allclose(points[-1], reference[-1], atol=1e-12)
    for interval in ((0.0, length + 1e-5), (-1e-5, length), (5.0, 4.0), (length, length + 1e-13)):
        with pytest.raises(ValueError):
            build_road_boundaries(reference, 1, 1, retained_interval=interval)


@pytest.mark.parametrize("disconnected", [False, True])
def test_corner_surface_retains_all_area_but_discards_line_remnants(monkeypatch, disconnected):
    from shapely.geometry import GeometryCollection, LineString, Polygon

    from tactics2d.map.generator.road_surface import RoadRegion, round_region_corners

    original_union = Polygon.union
    pavement = box(0.0, 0.0, 10.0, 10.0).difference(box(4.0, 4.0, 6.0, 6.0))

    def union_with_remnant(first, second):
        parts = [original_union(first, second), LineString([(10.0, 5.0), (10.007, 5.0)])]
        if disconnected:
            parts.append(box(20.0, 20.0, 21.0, 21.0))
        return GeometryCollection(parts)

    monkeypatch.setattr(Polygon, "union", union_with_remnant)
    if disconnected:
        with pytest.raises(RuntimeError, match="one valid surface"):
            round_region_corners(RoadRegion(pavement, {}), {}, radius_m=2.0)
    else:
        result = round_region_corners(RoadRegion(pavement, {}), {}, radius_m=2.0)
        assert result.pavement.geom_type == "Polygon"
        assert result.pavement.equals(pavement)


def test_corner_exposure_failure_retains_replanning_inputs():
    from shapely.geometry import LineString

    from tactics2d.map.generator.road_surface import (
        InterfaceExposureError,
        RoadRegion,
        round_region_corners,
    )

    # An interface inside the footprint must remain a recoverable layout
    # failure, with the exact geometry available to the outer planner.
    key = (3, 7)
    region = RoadRegion(box(-10, -10, 10, 10), {key: 5.0})
    approaches = {key: (LineString([(0, 0), (20, 0)]), 2.0, 5.0, 15.0)}
    with pytest.raises(InterfaceExposureError) as caught:
        round_region_corners(region, approaches, radius_m=4.0)
    assert caught.value.key == key
    assert caught.value.report["buried_section_m"] > 0.01
    assert caught.value.replay["region"] is region
    assert caught.value.replay["approaches"] is approaches


@pytest.mark.parametrize("cap", [2.0, 10.0])
def test_shared_surface_advancing_interfaces_preserve_inputs(cap):
    from tactics2d.map.generator.road_surface import InterfaceExposureError, plan_region_surface

    approaches = {
        (0, index): (LineString([(0, 0), endpoint]), 3.0, 1.0, cap)
        for index, endpoint in enumerate([(20, 0), (0, 20), (-20, 0), (0, -20)])
    }
    before = {
        key: (line.wkb, width, lower, upper)
        for key, (line, width, lower, upper) in approaches.items()
    }
    if cap == 2.0:
        with pytest.raises(InterfaceExposureError) as caught:
            plan_region_surface([], approaches)
        assert caught.value.key == (0, 0)
        assert caught.value.report["reason"] == "budget_exhausted"
    else:
        region = plan_region_surface([], approaches)
        assert region.stations == {key: 3.0 for key in approaches}
        assert region.pavement.equals(box(-3, -3, 3, 3))
        cache = {}
        for _ in range(2):
            replay = plan_region_surface([], approaches, station_cache=cache)
            assert replay.stations == region.stations
            assert replay.pavement.wkb == region.pavement.wkb
    assert before == {
        key: (line.wkb, width, lower, upper)
        for key, (line, width, lower, upper) in approaches.items()
    }


def _arm(heading, radius=30.0, incoming=1, outgoing=1):
    point = radius * np.array([np.cos(heading), np.sin(heading)])
    return build_arm_section(point, heading, incoming, outgoing)


def _assert_draft(draft, interfaces):
    assert isinstance(draft, DraftMap)
    assert draft.interface_names == interfaces
    assert draft.lanes
    assert inspect_lane_geometry(draft)["status"] == "passed"


def test_draft_map_composes_connects_and_commits_independent_copies():
    first = Road().build(np.array([0.0, 0.0]), 0.0, np.array([20.0, 0.0]), 0.0, 2)
    second = Road().build(np.array([20.0, 0.0]), 0.0, np.array([40.0, 0.0]), 0.0, 2)
    assembly = DraftMap()
    assembly.include(first, namespace="first")
    assembly.include(second, namespace="second")

    assert assembly.connect("first.out", "second.in") == 2
    gaps = {}
    report = inspect_map_connections(assembly, check_center_gaps=gaps.update)
    assert len(gaps) == 2
    assert max(gaps.values()) < 1e-8
    assert report["status"] == "passed"

    target = Map(name="committed")
    assembly.commit(target, prefix="map_")
    assert len(target.lanes) == 4
    original = next(iter(assembly.lanes.values()))
    copied = target.lanes[f"map_{original.id_}"]
    assert copied is not original


@pytest.mark.parametrize("warm_index", [False, True])
def test_draft_copy_preserves_registration_and_isolates_edits(warm_index):
    road = Road().build([0, 0], 0, [20, 0], 0, 1)
    draft = DraftMap()
    draft.include(road, namespace="first")
    draft.expose("first.out", name="exit")
    loose_lane = next(iter(road.lanes.values()))
    draft.lanes[loose_lane.id_] = loose_lane
    window = (-10, 30, -10, 10)
    if warm_index:
        assert set(draft.query_bbox(window)) == set(draft.ids)

    copied = draft.copy()
    assert copied.ids == draft.ids
    assert copied.interface_names == draft.interface_names
    assert copied.interface("exit") is copied.interface("first.out")
    assert set(copied.query_bbox(window)) == set(draft.ids)
    assert loose_lane.id_ in copied.lanes and loose_lane.id_ not in copied.ids

    copied.lanes[loose_lane.id_].custom_tags["copied"] = True
    copied.include(road, namespace="second")
    assert "copied" not in loose_lane.custom_tags
    assert "second.in" not in draft.interface_names
    assert set(draft.query_bbox(window)) == set(draft.ids) < set(copied.query_bbox(window))


def test_generated_centerline_is_independent_of_input_and_draft_copy():
    from tactics2d.map.generator.road_segment.elements import build_lane_from_boundaries

    points = np.array([[0.0, 0.0], [5.0, 0.25], [10.0, 0.0]])
    lane = build_lane_from_boundaries(
        "entry", [(0, 1), (10, 1)], [(0, -1), (10, -1)], None, None, centerline=points
    )
    copied = DraftMap.from_elements(lanes=[lane]).copy().lanes["entry"]
    points[1, 1] = 0.5
    assert copied.centerline().equals_exact(lane.centerline(), 0)

    copied.set_centerline(None)
    assert copied.explicit_centerline is None
    assert copied.centerline().bounds == (0.0, 0.0, 10.0, 0.0)
    assert lane.centerline(2.0) is lane.explicit_centerline
    assert lane.centerline().coords[1] == (5.0, 0.25)


def test_draft_map_boundary_remains_correct_after_deferred_construction():
    draft = Road().build(np.array([2.0, -3.0]), 0.0, np.array([22.0, -3.0]), 0.0, 1)

    assert draft.boundary == (2.0, 22.0, -5.0, -1.0)

    extension = Road().build(np.array([22.0, -3.0]), 0.0, np.array([42.0, -3.0]), 0.0, 1)
    draft.include(extension, namespace="extension")
    assert draft.boundary == (2.0, 42.0, -5.0, -1.0)


def test_draft_map_rejects_incompatible_interfaces():
    first = Road().build(np.array([0.0, 0.0]), 0.0, np.array([20.0, 0.0]), 0.0, 2)
    second = Road().build(np.array([20.0, 0.0]), 0.0, np.array([40.0, 0.0]), 0.0, 1)
    assembly = DraftMap()
    assembly.include(first, namespace="first")
    assembly.include(second, namespace="second")
    with pytest.raises(ValueError, match="lane counts differ"):
        assembly.connect("first.out", "second.in")


@pytest.mark.parametrize("approaching", [True, False])
def test_attach_lanes_preserves_target_and_links_both_directions(approaching):
    first = Road().build(np.array([0.0, 0.0]), 0.0, np.array([25.0, 0.0]), 0.0, 2)
    second = Road().build(np.array([20.0, 0.0]), 0.0, np.array([40.0, 0.0]), 0.0, 2)
    assembly = DraftMap()
    assembly.include(first, namespace="first")
    assembly.include(second, namespace="second")
    outgoing, incoming = assembly.interface("first.out"), assembly.interface("second.in")
    existing, target = (outgoing, incoming) if approaching else (incoming, outgoing)
    attached = attach_lanes_to_interface(
        assembly.lanes, existing.lane_ids, target, approaching=approaching
    )

    assert len(attached) == 2
    for lane_id, (other_id,) in attached:
        before, after = (lane_id, other_id) if approaching else (other_id, lane_id)
        end = assembly.lanes[before].centerline().coords[-1]
        assert end[0] == pytest.approx(20 if approaching else 25)
        np.testing.assert_allclose(end, assembly.lanes[after].centerline().coords[0])
        assert after in assembly.lanes[before].successors
        assert before in assembly.lanes[after].predecessors


def _straight_lane(name, start, end):
    return Lane(name, LineString([(start, 2), (end, 2)]), LineString([(start, -2), (end, -2)]))


def test_lane_alignment_and_clipping_preserve_the_opposite_end():
    road, successor = _straight_lane("road", 0, 10), _straight_lane("next", 10.5, 20)
    assert not align_lane_end(road, successor, max_gap_m=0.49)
    assert road.centerline().coords[-1] == (10, 0)
    assert align_lane_end(road, successor, max_gap_m=0.5)
    assert road.centerline().coords[-1] == successor.centerline().coords[0]

    previous = _straight_lane("previous", -5, 2)
    clip_lane_to_adjacent(road, previous, lane_at_end=False, adjacent_at_start=False)
    assert road.geometry.bounds == (2, -2, 10.5, 2)
    assert road.centerline().coords[-1] == successor.centerline().coords[0]
    assert road.centerline().coords[0] == previous.centerline().coords[-1]


def test_lane_alignment_and_clipping_cannot_consume_the_entire_lane():
    road, successor = _straight_lane("road", 0, 0.5), _straight_lane("next", 0, 10)
    original = road.geometry.wkb, road.centerline().wkb

    assert not align_lane_end(road, successor, max_gap_m=0.5)
    with pytest.raises(ValueError, match="no valid lane"):
        clip_lane_to_adjacent(road, successor, lane_at_end=True, adjacent_at_start=True)
    assert (road.geometry.wkb, road.centerline().wkb) == original


def test_draft_interface_exposes_physical_cross_section():
    draft = Road().build(np.array([0.0, 0.0]), 0.0, np.array([20.0, 0.0]), 0.0, 2)
    interface = draft.interface("out")
    boundaries = interface_boundary_points(interface, draft.lanes)
    slots = interface_slots(interface, draft.lanes)
    approach = fit_approach_reference(
        np.array([[10.0, 1.0], interface.point]), interface, incoming=True, road_heading=0.0
    )

    assert boundaries.shape == (3, 2)
    assert len(slots) == 2
    assert all(slot.lane_ids for slot in slots)
    assert np.allclose(approach[-1], interface.point)


def test_interface_slots_include_cross_sections_without_connector_lanes():
    draft = DraftMap()
    draft.add_interface(
        "in",
        point=np.array([4.0, 6.0]),
        heading=0.0,
        lane_count=2,
        lane_width=3.5,
        speed_limit=30.0,
        flow="in",
        lane_groups=((), ()),
    )

    slots = interface_slots(draft.interface("in"), draft.lanes)

    assert len(slots) == 2
    assert slots[0].lane_ids == ()
    np.testing.assert_allclose(slots[0].left_point, [4.0, 9.5])
    np.testing.assert_allclose(slots[1].right_point, [4.0, 2.5])


@pytest.mark.parametrize(
    "backward, names",
    [(0, ("in", "out")), (1, ("forward_in", "forward_out", "backward_in", "backward_out"))],
)
def test_road_uses_one_api_for_one_and_two_way(backward, names):
    draft = Road().build(
        np.array([0.0, 0.0]),
        0.0,
        np.array([40.0, 5.0]),
        0.1,
        forward_lane_count=2,
        backward_lane_count=backward,
    )
    _assert_draft(draft, names)
    assert len(draft.lanes) == 2 + backward


def test_road_transition_uses_named_interfaces():
    draft = RoadTransition().build(
        np.array([0.0, 0.0]), 0.0, np.array([80.0, 4.0]), 0.05, start_lane_count=2, end_lane_count=3
    )
    _assert_draft(draft, ("in", "out"))
    assert draft.interface("in").lane_count == 2
    assert draft.interface("out").lane_count == 3


@pytest.mark.parametrize("side, widening", [("left", True), ("right", False)])
def test_transition_at_pinned_narrow_end_opens_only_the_taper(side, widening):
    start, end = (1, 2) if widening else (2, 1)
    x = 0 if widening else 40
    points = np.array([[x, 0], [x, -3.5]])
    draft = RoadTransition(change_side=side, lane_side="right", step_size=0.25).build_on_reference(
        np.array([[0, 0], [40, 0]]),
        start,
        end,
        -3.5 * np.arange(end + 1),
        start_boundary_points=points if widening else None,
        end_boundary_points=None if widening else points,
        start_heading=0.0 if widening else None,
        end_heading=None if widening else 0.0,
    )

    _assert_draft(draft, ("in", "out"))
    narrow = draft.interface("in" if widening else "out")
    wide = draft.interface("out" if widening else "in")
    np.testing.assert_allclose(interface_boundary_points(narrow, draft.lanes), points)
    (through_id,) = narrow.lane_ids
    (taper_id,) = set(wide.lane_ids) - {through_id}
    through, taper = draft.lanes[through_id], draft.lanes[taper_id]
    tip, neighbor = (0, 1) if widening else (-1, -2)
    for edge in (through.left_side, through.right_side):
        assert edge.coords[tip][1] == pytest.approx(edge.coords[neighbor][1])
    assert taper.left_side.coords[tip] == taper.right_side.coords[tip]
    assert taper.left_side.coords[neighbor][1] > taper.right_side.coords[neighbor][1]


def test_transition_rejects_reversed_boundaries_at_the_narrow_end():
    transition = RoadTransition(change_side="right", lane_side="right", step_size=0.25)
    with pytest.raises(ValueError, match="valid road cross-section"):
        transition.build_on_reference(
            np.array([[0, 0], [40, 0]]),
            2,
            1,
            np.array([0, -3.5]),
            end_boundary_points=np.array([[40, -3.5], [40, 0]]),
            end_heading=0.0,
        )


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("repeat_corner", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_road_transition_separates_bend_and_lane_count_change(reverse, repeat_corner):
    path = np.array([[0.0, 0.0], [60.0, 0.0], [60.0, 40.0]])
    if repeat_corner:
        path = path[[0, 1, 1, 2]]
    start, end, counts = 0.0, np.pi / 2, (2, 1)
    if reverse:
        path = path[::-1]
        start, end, counts = -np.pi / 2, np.pi, (1, 2)
    model = RoadTransition(change_side="right", lane_side="right", step_size=0.1)

    modules = model.build_phases_on_reference(
        LineString(path), start, end, *counts, taper_step_m=42.0
    )

    assert len(modules) == 2
    taper, bend = modules[::-1] if reverse else modules
    assert min(lane.centerline().length for lane in taper.lanes.values()) >= 42.0 - 0.1
    assert bend.interface("in").lane_count == bend.interface("out").lane_count == 1
    np.testing.assert_allclose(modules[0].interface("out").point, modules[1].interface("in").point)
    assert modules[1].interface("in").heading == pytest.approx(np.pi if reverse else 0.0)


def test_road_transition_search_stays_within_reference_bounds():
    model = RoadTransition(change_side="right", lane_side="right", step_size=0.1)

    result = model.search_within_reference_bounds(
        np.array([[0.0, 0.0], [60.0, 0.0]]),
        np.array([[60.0, 0.0], [60.0, 50.0]]),
        np.array([60.0, 0.0]),
        np.array([42.0, 10.0]),
        np.array([55.0, 30.0]),
        2,
        1,
        42.0,
    )

    assert result.modules
    assert np.all(result.spans_m >= [42.0, 10.0])
    assert np.all(result.spans_m <= [55.0, 30.0])


@pytest.mark.parametrize("maximum, rejected", [([55.0, 30.0], 5), ([5.0, 5.0], 7)])
def test_transition_span_retries_keep_order_and_taper_requirement(maximum, rejected):
    model = RoadTransition(change_side="right", lane_side="right")
    args = ([(0, 0), (60, 0)], [(60, 0), (60, 50)], (60, 0), [1, 1], maximum, 2, 1, 42.0)
    if rejected == 7:
        with pytest.raises(TransitionSearchError) as failure:
            model.search_within_reference_bounds(*args)
        attempts = failure.value.attempts
    else:
        result = model.search_within_reference_bounds(*args)
        attempts = result.attempts
        np.testing.assert_array_equal(result.spans_m, [28.0, 15.5])
        result.spans_m.resize(3, refcheck=False)
        result.spans_m[0] = 0.0
    fractions = np.array([0.0, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0])[:rejected]
    expected = 1.0 + fractions[:, None] * (np.asarray(maximum) - 1.0)
    np.testing.assert_array_equal([attempt["spans_m"] for attempt in attempts], expected)
    assert {attempt["error"] for attempt in attempts} == {
        "curved lane transition has no separately reserved bend interval"
    }


def test_fork_and_merge_use_domain_interface_names():
    fork = Fork().build(
        np.array([0.0, 0.0]),
        0.0,
        np.array([100.0, 0.0]),
        0.0,
        np.array([80.0, -35.0]),
        -0.4,
        main_lane_count=2,
        branch_lane_count=1,
    )
    merge = Merge().build(
        np.array([0.0, 0.0]),
        0.0,
        np.array([20.0, -35.0]),
        0.4,
        np.array([100.0, 0.0]),
        0.0,
        main_lane_count=2,
        branch_lane_count=1,
    )
    _assert_draft(fork, ("main_in", "main_out", "branch_out"))
    _assert_draft(merge, ("main_in", "main_out", "branch_in"))
    for draft, side_key in ((fork, "fork_side"), (merge, "merge_side")):
        split = [
            line.custom_tags
            for line in draft.roadlines.values()
            if line.custom_tags.get("opening_hidden")
        ]
        assert [tags["segment"] for tags in split] == [
            "before_branch_opening",
            "after_branch_opening",
        ]
        assert all(tags[side_key] == "right" for tags in split)


@pytest.mark.parametrize(
    "builder, ramp_point, ramp_heading, ramp_name",
    [
        (ExitRamp(), np.array([80.0, -35.0]), -0.4, "ramp_out"),
        (EntranceRamp(), np.array([20.0, -35.0]), 0.4, "ramp_in"),
    ],
)
def test_ramps_use_domain_interface_names(builder, ramp_point, ramp_heading, ramp_name):
    common = dict(
        main_start_point=np.array([0.0, 0.0]),
        main_start_heading=0.0,
        main_end_point=np.array([100.0, 0.0]),
        main_end_heading=0.0,
        main_lane_count=2,
    )
    if ramp_name == "ramp_out":
        common.update(ramp_end_point=ramp_point, ramp_end_heading=ramp_heading)
    else:
        common.update(ramp_start_point=ramp_point, ramp_start_heading=ramp_heading)
    draft = builder.build(**common)
    assert isinstance(draft, DraftMap)
    assert draft.interface_names == ("main_in", "main_out", ramp_name)
    assert draft.lanes


@pytest.mark.parametrize("side,sign", [("left", 1), ("right", -1)])
def test_exit_ramp_keeps_auxiliary_markings_on_the_correct_side(side, sign):
    draft = ExitRamp(ramp_side=side).build(
        [0, 0], 0, [230, 0], 0, [195, sign * 36], sign * 0.4, main_lane_count=3
    )
    connector = draft.lanes[draft.interface("ramp_out").lane_groups[0][0]]
    (auxiliary_id,) = connector.predecessors
    auxiliary = draft.lanes[auxiliary_id]
    assert int(auxiliary.id_) + 3 == int(connector.id_)
    for lane in (auxiliary, connector):
        for offset, boundary in enumerate(("left", "right"), start=-2):
            (line_id,) = lane.line_ids[boundary]
            assert int(line_id) == int(lane.id_) + offset
            tags = draft.roadlines[line_id].custom_tags
            assert tags["side"] == boundary
            if lane is auxiliary:
                assert tags["segment"] == "exit_auxiliary_taper_parallel"
                assert tags["marking_pattern"] == ("solid" if boundary == side else "dashed")
            else:
                assert tags["segment"] == "exit_connector"
                assert tags["ramp_side"] == side


def test_intersection_builds_only_requested_movements():
    arms = [_arm(h) for h in (0.0, np.pi / 2, np.pi, 3 * np.pi / 2)]
    movements = {(0, 2): ((0, 0),), (1, 3): ((0, 0),)}
    draft = Intersection(turn_radius_m={"right": 3.0, "left": 3.0, "straight": 3.0}).build(
        np.zeros(2), arms, movements=movements, pavement=box(-31.0, -31.0, 31.0, 31.0)
    )
    assert draft.interface_names == tuple(
        name for index in range(4) for name in (f"arm_{index}_in", f"arm_{index}_out")
    )
    assert {
        (lane.custom_tags["from_arm"], lane.custom_tags["to_arm"]) for lane in draft.lanes.values()
    } == {(0, 2), (1, 3)}
    for lane in draft.lanes.values():
        assert isinstance(lane.explicit_centerline, LineString)
        assert "centerline" not in lane.custom_tags
        for side, offset in (("left", 2), ("right", 1)):
            (boundary_id,) = lane.line_ids[side]
            boundary = draft.roadlines[boundary_id]
            assert int(boundary_id) == int(lane.id_) - offset
            assert boundary.type_ == boundary.subtype == "virtual"
            assert boundary.custom_tags["side"] == side
            assert boundary.custom_tags["marking_token"] == "intersection_connection"
            assert boundary.custom_tags["turn"] == lane.custom_tags["turn"]


@pytest.mark.parametrize("driving_side", ["right", "left"])
def test_intersection_plan_respects_lane_use(driving_side):
    arms = [_arm(h, incoming=2, outgoing=2) for h in (0.0, np.pi / 2, np.pi, 3 * np.pi / 2)]
    arms[0]["lane_use"] = {0: ("straight",), 1: ("left",)}

    movements = Intersection(driving_side=driving_side).plan(arms)

    assert (0, 1) not in movements
    assert movements[0, 2] == ((0, 0), (0, 1))
    assert movements[0, 3] == ((1, 0),)


def test_synchronized_intersection_reuses_only_failed_stations(monkeypatch):
    model = Intersection(step_size=0.25)
    references = [np.array([[0, 0], xy]) for xy in [(100, 0), (0, 100), (-100, 0), (0, -100)]]
    arms = [
        dict(
            incoming_lane_count=1,
            outgoing_lane_count=1,
            available_length_m=100,
            speed_limit=30,
            turn_pocket=False,
            socket_max_m=45,
        )
        for _ in references
    ]
    args = model, np.zeros(2), arms, references, [10] * len(arms)
    draft, attempts = try_build_intersection_on_references(*args)
    assert draft and [a["success"] for a in attempts] == [False, True]
    assert attempts[1]["stations_m"] == [18.75] * 4
    calls = []
    build = model.build

    def track(center, placed, **options):
        calls.append(placed)
        return build(center, placed, **options)

    monkeypatch.setattr(model, "build", track)
    repeated, replay = try_build_intersection_on_references(*args, previous_attempts=attempts)
    assert repeated and replay == attempts and len(calls) == 1
    planned = model.classified_movements(calls[0])
    assert planned[0, 2] == {"turn": "straight", "pairs": [(0, 0)]}
    assert model.plan(calls[0]) == {pair: tuple(move["pairs"]) for pair, move in planned.items()}


@pytest.mark.smoke
@pytest.mark.parametrize("driving_side", ["right", "left"])
def test_intersection_turns_join_physical_slots(driving_side):
    arms = [_arm(h, incoming=2, outgoing=2) for h in (0.0, np.pi / 2, np.pi, 3 * np.pi / 2)]
    junction = Intersection(driving_side=driving_side)
    draft = junction.build(np.zeros(2), arms, pavement=box(-40.0, -40.0, 40.0, 40.0))
    turns = {
        lane.custom_tags["turn"]: lane
        for lane in draft.lanes.values()
        if lane.custom_tags["from_arm"] == 0 and lane.custom_tags["turn"] != "straight"
    }
    # Traffic from the east travels west. The leftmost slot is 1.75 m north
    # of the divider; the rightmost slot is 5.25 m north.
    for turn, index, start, end in (
        ("left", 0, (30.0, 1.75), (-1.75, -30.0)),
        ("right", 1, (30.0, 5.25), (5.25, 30.0)),
    ):
        lane = turns[turn]
        assert (
            lane.custom_tags["incoming_lane_index"]
            == lane.custom_tags["outgoing_lane_index"]
            == index
        )
        points = np.asarray(lane.centerline().coords)
        np.testing.assert_allclose(points[[0, -1]], [start, end], atol=1e-8)


@pytest.mark.parametrize(
    "driving_side, right_sources, left_sources", [("right", [2], [0, 1]), ("left", [1, 2], [0])]
)
def test_intersection_tee_reserves_near_side_slot(driving_side, right_sources, left_sources):
    arms = [_arm(h, incoming=3, outgoing=2) for h in (0.0, np.pi / 2, 3 * np.pi / 2)]
    plans = Intersection(driving_side=driving_side).plan(arms)
    assert plans[0, 1] == tuple((source, 1) for source in right_sources)
    assert plans[0, 2] == tuple((source, 0) for source in left_sources)


@pytest.mark.parametrize("driving_side", ["right", "left"])
@pytest.mark.parametrize(
    "extra_arms, straight_sources",
    [
        ([], [0, 1, 2]),
        ([np.pi / 2], [0, 1]),
        ([-np.pi / 2], [1, 2]),
        ([np.pi / 2, -np.pi / 2], [1]),
    ],
)
def test_three_lane_approach_reserves_only_available_turns(
    driving_side, extra_arms, straight_sources
):
    arms = [_arm(h, incoming=3, outgoing=3) for h in [0.0, np.pi, *extra_arms]]
    plans = Intersection(driving_side=driving_side).plan(arms)
    assert sorted({slot for slot, _ in plans[0, 1]}) == straight_sources
    assert {slot for (arm, _), pairs in plans.items() if arm == 0 for slot, _ in pairs} == {0, 1, 2}


def test_default_straight_lane_reservations():
    from tactics2d.map.generator.road_segment.intersection.movement import pair_movement_lanes

    assert pair_movement_lanes("straight", 3, 3) == [(1, 0), (1, 1), (1, 2)]


@pytest.mark.parametrize(
    "driving_side, right_sources, left_sources",
    [("right", [2], [0, 1, 2]), ("left", [0, 1, 2], [0])],
)
def test_connectivity_turns_preserve_slot_order(driving_side, right_sources, left_sources):
    arms = [_arm(h, incoming=3, outgoing=2) for h in (0.0, np.pi / 2, np.pi, 3 * np.pi / 2)]
    plans = Intersection(connector_policy="connectivity", driving_side=driving_side).plan(arms)
    assert plans[0, 1] == tuple((source, 1) for source in right_sources)
    assert plans[0, 2] == ((0, 0), (1, 0), (2, 1))
    assert plans[0, 3] == tuple((source, 0) for source in left_sources)


def test_roundabout_builds_ring_and_named_arm_interfaces():
    arms = [_arm(h, incoming=2, outgoing=2) for h in (0.0, np.pi / 2, np.pi, 3 * np.pi / 2)]
    draft = Roundabout(ring_radius=12.0).build(np.zeros(2), arms)
    assert draft.interface_names == tuple(
        name for index in range(4) for name in (f"arm_{index}_in", f"arm_{index}_out")
    )
    assert any((lane.custom_tags or {}).get("type") == "entry" for lane in draft.lanes.values())
    assert draft.junctions
    assert inspect_lane_geometry(draft)["status"] == "passed"

    sections = [lane for lane in draft.lanes.values() if lane.custom_tags.get("segment") == 0]
    opening = [
        lane
        for lane in draft.lanes.values()
        if lane.custom_tags.get("type") == "opening" and lane.custom_tags["arm"] == 0
    ]
    assert [lane.custom_tags["opening_part"] for lane in opening] == [0, 1, 2] * 2
    for inner, outer in [sections, *zip(opening[:3], opening[3:])]:
        assert inner.right_neighbors == {outer.id_}
        assert outer.left_neighbors == {inner.id_}
        for lane in (inner, outer):
            outer_id = lane.line_ids["right"][0]
            inner_id = lane.line_ids["left"][0]
            assert int(outer_id) + 1 == int(inner_id) == int(lane.id_) - 1
            assert draft.roadlines[outer_id].custom_tags["side"] == "outer"
            assert draft.roadlines[inner_id].custom_tags["side"] == "inner"
    for lane, following in zip(opening[2::3], sections):
        assert lane.successors == {following.id_}


def test_roundabout_asymmetric_arm_pins_entry_and_exit_to_their_ring_lanes():
    arms = [_arm(0.0, radius=40.0, incoming=2)]
    arms.extend(_arm(h, radius=40.0) for h in (np.pi / 2, np.pi, 3 * np.pi / 2))
    draft = Roundabout(ring_radius=12.0).build(np.zeros(2), arms)
    entries = [draft.lanes[i] for (i,) in draft.interface("arm_0_in").lane_groups]
    exits = [draft.lanes[i] for (i,) in draft.interface("arm_0_out").lane_groups]
    assert [lane.custom_tags["ring_lane_index"] for lane in entries] == [0, 1]
    assert [lane.custom_tags["ring_lane_index"] for lane in exits] == [1]
    first = int(entries[0].id_)
    assert [int(lane.id_) for lane in entries + exits] == [first, first + 3, first + 6]

    # The road end is offset by half the 2.8 m splitter and a half-lane per side.
    for lane, kind, ring_end, road_y in (
        (entries[0], "entry", -1, 3.15),
        (entries[1], "entry", -1, 6.65),
        (exits[0], "exit", 0, -3.15),
    ):
        assert lane.custom_tags["type"] == kind
        assert 20 <= lane.custom_tags[f"{kind}_angle_deg"] <= 60 + 1e-9
        road_end = 0 if ring_end == -1 else -1
        np.testing.assert_allclose(lane.centerline().coords[road_end], [40, road_y], atol=1e-9)
        (ring_id,) = lane.successors if kind == "entry" else lane.predecessors
        ring = draft.lanes[ring_id]
        assert ring.custom_tags["ring_lane_index"] == lane.custom_tags["ring_lane_index"]
        for side in ("left", "right"):
            (line_id,) = lane.line_ids[side]
            line = draft.roadlines[line_id]
            assert line.type_ == line.subtype == "virtual"
            assert line.custom_tags["marking_token"] == "dotted_white"
            assert line.custom_tags["side"] == side
            assert line.custom_tags["role"] == f"{kind}_connection_boundary"
            (ring_line_id,) = ring.line_ids[side]
            ring_line = draft.roadlines[ring_line_id]
            np.testing.assert_allclose(
                line.geometry.coords[ring_end], ring_line.geometry.coords[road_end], atol=1e-9
            )


def test_intersection_and_roundabout_build_on_references():
    references = [
        np.array([[0.0, 0.0], [40.0, 0.0]]),
        np.array([[0.0, 0.0], [0.0, 40.0]]),
        np.array([[0.0, 0.0], [-40.0, 0.0]]),
    ]
    arm_specs = [
        {"incoming_lane_count": 1, "outgoing_lane_count": 1, "lane_width": 3.5, "speed_limit": 30.0}
        for _ in references
    ]
    station_ranges = [(25.0, 30.0)] * 3
    intersection, stations = Intersection(
        turn_radius_m={"right": 3.0, "left": 3.0, "straight": 3.0}
    ).build_on_references(
        center=np.zeros(2), references=references, arms=arm_specs, station_ranges=station_ranges
    )
    roundabout, roundabout_stations = Roundabout(ring_radius=10.0).build_on_references(
        center=np.zeros(2), references=references, arms=arm_specs, station_ranges=station_ranges
    )
    assert set(stations) == {0, 1, 2}
    assert set(roundabout_stations) == {0, 1, 2}
    assert intersection.lanes
    assert roundabout.lanes


def test_bundle_reuse_rechecks_pavement_and_does_not_share_arrays(monkeypatch):
    from tactics2d.map.generator.road_segment.intersection import bundle
    from tactics2d.map.generator.road_segment.intersection.construction_cache import (
        reuse_construction,
    )

    calls = []
    construct = bundle._construct_bundle

    def counted(*args, **kwargs):
        calls.append(1)
        return construct(*args, **kwargs)

    monkeypatch.setattr(bundle, "_construct_bundle", counted)
    args = ([(0, 0)], [np.array([0.0, 0.0])], [np.array([20.0, 0.0])], 0.0, 0.0, 3.5, 6.0, 0.5)
    with reuse_construction():
        first, _ = bundle.connector_bundle_geometries(*args, pavement=box(-5, -5, 25, 5))
        expected = first[0, 0][0].copy()
        first[0, 0][0][:] = 999
        second, _ = bundle.connector_bundle_geometries(*args, pavement=box(-6, -6, 26, 6))
        np.testing.assert_array_equal(second[0, 0][0], expected)
        assert len(calls) == 1
        for _ in range(2):
            with pytest.raises(ValueError, match="no valid curvature"):
                bundle.connector_bundle_geometries(*args, pavement=box(100, 100, 110, 110))
        assert len(calls) == 2
    bundle.connector_bundle_geometries(*args, pavement=box(-5, -5, 25, 5))
    assert len(calls) == 3


def test_connector_failure_reuse_is_local_to_tested_surfaces(monkeypatch):
    from tactics2d.map.generator.road_segment.intersection import bundle
    from tactics2d.map.generator.road_segment.intersection.construction_cache import (
        reuse_construction,
    )

    calls = []
    search = bundle.search_connector_geometry

    def counted(*args, **kwargs):
        calls.append(1)
        return search(*args, **kwargs)

    monkeypatch.setattr(bundle, "search_connector_geometry", counted)
    args = ([(0, 0)], [np.array([0.0, 0.0])], [np.array([20.0, 0.0])], 0.0, 0.0, 3.5, 6.0, 0.5)
    narrow = box(-5, -1, 25, 1)
    with reuse_construction():
        for pavement in (narrow, narrow.union(box(100, 100, 110, 110))):
            with pytest.raises(ValueError, match="no valid curvature"):
                bundle.connector_bundle_geometries(*args, pavement=pavement)
        assert len(calls) == 1
        geometry, _ = bundle.connector_bundle_geometries(*args, pavement=box(-5, -2, 25, 2))
        assert (0, 0) in geometry
        assert len(calls) == 2


@pytest.mark.parametrize("gap", [0.0009, 0.0011])
def test_region_paths_join_only_matching_internal_sections(gap):
    from tactics2d.map.generator.road_segment.intersection.surface import (
        assemble_lane_paths,
        plan_region_movements,
    )

    model = Intersection()
    arms = [_arm(np.pi), _arm(0)]
    pavement = box(-31, -5, 31, 5)
    plan = {(0, 1): dict(pairs=[(0, 0)], min_radius_m=6.0)}
    paths = []
    for prefix, states, sections in [
        ("a_", (0, 1), [arms[0], build_arm_section((0, 0), 0.0, 1, 1)]),
        ("b_", (1, 2), [build_arm_section((gap, 0), np.pi, 1, 1), arms[1]]),
    ]:
        selected = plan_region_movements(pavement, sections, plan, model=model)
        paths.append((prefix, states, [selected[0, 1, 0, 0]]))
    args = pavement, arms, [[0], []], [[], [2]], paths, [("a_", 3, "intersection")]
    if gap > 0.001:
        with pytest.raises(ValueError, match="centers differ"):
            assemble_lane_paths(*args, next_id=8)
        lane, lines = paths[0][2][0]
        assert [x.id_ for x in (*lines, lane)] == ["0", "1", "2"]
        mirrored = [build_arm_section((-gap, 0), np.pi, 1, 1), arms[1]]
        selected = plan_region_movements(pavement, mirrored, plan, model=model)
        paths.append(("c_", (1, 2), [selected[0, 1, 0, 0]]))
        with pytest.raises(ValueError, match="centers differ"):
            assemble_lane_paths(*args, next_id=8)
        return
    draft = assemble_lane_paths(*args, next_id=8)
    assert draft.lanes["a_2"].successors == {"b_2"}
    assert draft.lanes["b_2"].predecessors == {"a_2"}
    assert draft.interface("arm_0_in").lane_ids == ("a_2",)
    assert draft.interface("arm_1_out").lane_ids == ("b_2",)
    assert draft.lanes["b_2"].line_ids == {"left": ["b_0"], "right": ["b_1"]}


def test_region_reads_guide_slots_only_for_indirect_routes():
    from tactics2d.map.generator.road_segment.intersection.surface import (
        build_region_movement_geometries,
        guided_movement_geometries,
    )

    model = Intersection()
    arms = [_arm(np.pi), _arm(0)]
    pavement = box(-31, -5, 31, 5)
    guide = build_arm_section((0, 0), 0.0, 1, 1)
    route = dict(
        from_arm=0,
        to_arm=1,
        incoming_lane_index=0,
        outgoing_lane_index=0,
        min_radius_m=6.0,
        guides=[dict(arm=guide, lane=0)],
    )
    curves = build_region_movement_geometries(pavement, arms, [route], model=model)
    assert list(curves) == [(0, 1, 0, 0)]
    with pytest.raises(ValueError, match="one slot per section"):
        guided_movement_geometries(
            *arms, [([guide], [(0, 0, 0, 1)])], pavement=pavement, model=model, radius=6.0
        )


def test_region_retry_checks_failed_movement_first_and_preserves_ids(monkeypatch):
    from tactics2d.map.generator.road_segment.intersection.construction_cache import (
        reuse_construction,
    )
    from tactics2d.map.generator.road_segment.intersection.surface import (
        IntersectionMovementError,
        build_intersection_in_region,
    )

    model = Intersection()
    arms = [_arm(angle) for angle in (0.0, 2.1, 4.2)]
    movements = [
        dict(from_arm=0, to_arm=j, incoming_lane_index=0, outgoing_lane_index=0, min_radius_m=6.0)
        for j in (1, 2)
    ]
    pavement = box(-50, -50, 50, 50)
    expected = build_intersection_in_region(pavement, arms, movements, model=model)
    build = model.build_movement_geometries
    calls = []
    fail = True

    def recorded(incoming, outgoing, pairs, **kwargs):
        target = next(i for i, arm in enumerate(arms) if arm is outgoing)
        calls.append(target)
        if fail and target == 2:
            raise ValueError("blocked test movement")
        return build(incoming, outgoing, pairs, **kwargs)

    monkeypatch.setattr(model, "build_movement_geometries", recorded)
    with reuse_construction():
        with pytest.raises(IntersectionMovementError):
            build_intersection_in_region(pavement, arms, movements, model=model)
        assert calls == [1, 2]
        calls.clear()
        with pytest.raises(IntersectionMovementError):
            build_intersection_in_region(pavement, arms, movements, model=model)
        assert calls == [2]
        fail = False
        actual = build_intersection_in_region(pavement, arms, movements, model=model)
    assert list(actual.lanes) == list(expected.lanes)
    for key in actual.lanes:
        assert actual.lanes[key].geometry.equals_exact(expected.lanes[key].geometry, 1e-9)
    assert actual.interface_names == expected.interface_names


@pytest.mark.parametrize("batched", [False, True])
def test_connector_optimizer_reuses_affine_samples_and_objective(monkeypatch, batched):
    from types import SimpleNamespace

    import scipy.optimize

    from tactics2d.interpolator import Bezier
    from tactics2d.map.generator.road_segment.intersection.connector import (
        search_connector_geometry,
    )

    calls = []
    parameters = np.array([0.3, 0.4, 0.7, -0.8])
    controls = np.array(
        [[0, 0], [3, 0], [6, 0], [20 / 3, 2.45], [40 / 3, -2.8], [12, 0], [16, 0], [20, 0]]
    )
    expected = Bezier.get_curve(controls, n_interpolation=41, order=7)

    def error(points):
        calls.append(points.copy())
        return 1.0

    def batch_error(points):
        assert points.shape == (1, 41, 2)
        return [error(points[0])]

    def optimize(objective, bounds, **kwargs):
        np.testing.assert_array_equal(
            objective(np.column_stack((parameters, parameters))), [1.0, 1.0]
        )
        assert kwargs["vectorized"] is True
        assert kwargs["updating"] == "deferred"
        assert objective(parameters) == 1.0
        assert not kwargs["callback"](parameters, 0.0)
        return SimpleNamespace(x=parameters)

    monkeypatch.setattr(scipy.optimize, "differential_evolution", optimize)
    with pytest.raises(ValueError, match="no valid curvature"):
        search_connector_geometry(
            np.array([0.0, 0.0]),
            0.0,
            np.array([20.0, 0.0]),
            0.0,
            3.5,
            6.0,
            0.5,
            lambda *args: False,
            None if batched else error,
            batch_surface_error=batch_error if batched else None,
        )
    assert len(calls) == 1
    np.testing.assert_allclose(calls[0], expected, atol=1e-12)


@pytest.mark.parametrize("outside_m2", [0.0099, 0.0101])
def test_bundle_scores_keep_candidate_order_and_pavement_threshold(monkeypatch, outside_m2):
    from tactics2d.map.generator.road_segment.intersection import bundle

    def search(*args, batch_surface_error, surface_failure_reason, **kwargs):
        straight = np.column_stack((np.linspace(0, 40, 17), np.zeros(17)))
        folded = straight.copy()
        folded[[6, 7]] = folded[[7, 6]]
        assert batch_surface_error(folded[None])[0] == 1e6
        assert surface_failure_reason() == "coupled_constraints"
        scores = batch_surface_error(np.stack((straight, folded, straight)))
        excess = max(0.0, outside_m2 - 0.01)
        np.testing.assert_allclose(scores, [excess, 1e6, excess], atol=1e-12)
        expected = "pavement_limited" if excess else "search_exhausted"
        assert surface_failure_reason() == expected

    monkeypatch.setattr(bundle, "search_connector_geometry", search)
    starts = np.array([[0, -1.0], [0, 1.0]])
    bundle.connector_bundle_geometries(
        [(0, 0), (1, 1)],
        starts,
        starts + [40, 0],
        0.0,
        0.0,
        2.0,
        6.0,
        0.5,
        pavement=box(-1, -3, 41, 2 - outside_m2 / 40),
    )


@pytest.mark.parametrize("merge", [False, True])
def test_bundle_batch_scores_match_split_and_merge_lanes(monkeypatch, merge):
    from tactics2d.map.generator.road_segment.intersection import bundle
    from tactics2d.map.generator.road_segment.intersection.connector import (
        evaluate_connector_surface,
        surface_outside_area,
    )

    start = np.zeros((1, 2))
    end = np.array([[0.0, -1.0], [0.0, 1.0]])
    if merge:
        start, end = end, start
    end = end + [20, 0]
    pavement = box(-1, -1.8, 21, 1.8)
    pairs = [(0, 0), (1, 0) if merge else (0, 1)]

    def search(*args, batch_surface_error, surface_failure_reason, **kwargs):
        s = np.linspace(0.0, 1.0, 21)
        straight = np.column_stack((s * 20, np.zeros_like(s)))
        progress = s**3 * (10.0 - 15.0 * s + 6.0 * s**2)
        expected = 0.0
        for i, j in pairs:
            center = straight.copy()
            center[:, 1] = start[i, 1] + progress * (end[j, 1] - start[i, 1])
            lane = evaluate_connector_surface(center, start[i], 0.0, end[j], 0.0, 2, 200)
            expected += 1000 * lane.curvature_excess
            expected += max(0.0, surface_outside_area(lane.polygon, pavement) - 0.01)
        np.testing.assert_allclose(batch_surface_error(straight[None]), [expected], rtol=1e-12)
        assert surface_failure_reason() == "coupled_constraints"

    monkeypatch.setattr(bundle, "search_connector_geometry", search)
    bundle.connector_bundle_geometries(pairs, start, end, 0.0, 0.0, 2, 200, 0.5, pavement=pavement)


def test_connector_templates_preserve_order_and_curvature_for_scoring():
    from tactics2d.map.generator.road_segment.intersection.connector import iter_connector_templates
    from tactics2d.map.generator.road_segment.reference_curve import connect_bezier, connect_fillet

    pose = np.zeros(2), 0.0, np.array([10.0, 10.0]), np.pi / 2, 0.25
    arc, bezier = iter_connector_templates(*pose, 3.5, 12.0)
    np.testing.assert_array_equal(arc.centerline, connect_fillet(*pose))
    np.testing.assert_array_equal(bezier.centerline, connect_bezier(*pose))
    assert arc.curvature_excess > 0 and bezier.curvature_excess > 0

    straight = np.zeros(2), 0.0, np.array([10.0, 0.0]), 0.0, 0.25
    (only,) = iter_connector_templates(*straight, 3.5, 12.0)
    np.testing.assert_array_equal(only.centerline, connect_bezier(*straight))


def test_connector_cubic_ties_follow_grid_order_and_stop_at_first_fit():
    from tactics2d.map.generator.road_segment.intersection.connector import (
        collect_construction_metrics,
        search_connector_geometry,
    )

    midpoints = []

    def accept_fifth(center, left, right, polygon):
        assert polygon.is_valid
        midpoints.append(center[len(center) // 2, 0])
        return len(midpoints) == 5

    with collect_construction_metrics() as metrics:
        result = search_connector_geometry(
            np.zeros(2),
            0.0,
            np.array([20.0, 0.0]),
            0.0,
            3.5,
            6.0,
            0.25,
            None,
            surface_check_with_polygon=accept_fifth,
        )

    # All straight cubics have the same score. Their midpoints identify the controls.
    np.testing.assert_allclose(midpoints, [10, 10, 9.475, 8.725, 8.35], rtol=0, atol=1e-12)
    assert result[0][len(result[0]) // 2, 0] == midpoints[-1]
    assert metrics["numeric_candidates"] == 64
    assert metrics["surface_rejections"] == 3
    assert metrics["primary_cubic_accepted"] == 1


def test_connector_uses_standard_reference_before_general_search():
    from tactics2d.map.generator.road_segment.intersection.connector import (
        collect_construction_metrics,
        search_connector_geometry,
    )

    with collect_construction_metrics() as metrics:
        geometry = search_connector_geometry(
            np.array([0.0, 0.0]), 0.0, np.array([20.0, 0.0]), 0.0, 3.5, 6.0, 0.5, lambda *_: True
        )

    np.testing.assert_allclose(geometry[0][[0, -1]], [[0.0, 0.0], [20.0, 0.0]])
    assert metrics["template_reference_accepted"] == 1
    assert "numeric_candidates" not in metrics


def test_interface_clipping_reconstructs_centerline_to_final_containment_contract():
    from shapely.geometry import LineString, Polygon

    from tactics2d.map.generator.road_segment.interface import (
        LaneInterfaceSlot,
        clip_lane_to_interface,
    )

    left = LineString([(0.0, 4.0), (10.0, 4.0)])
    right = LineString([(0.0, 0.0), (10.0, 0.0)])
    lane = Lane(
        "approach",
        left,
        right,
        centerline=LineString([(0, 2), (2, 2), (5, -0.005), (8, 2), (10, 2)]),
    )
    slot = LaneInterfaceSlot(0, ("connector",), np.array([10.0, 4.0]), np.array([10.0, 0.0]), 0.0)

    clip_lane_to_interface(lane, slot, at_end=True, heading=0.0)

    assert Polygon(lane.geometry).buffer(1e-6).covers(lane.centerline())
    assert lane.left_side.equals_exact(left, 1e-9)
    assert lane.right_side.equals_exact(right, 1e-9)
    np.testing.assert_allclose(lane.centerline().coords[-1], [10.0, 2.0])
    assert inspect_lane_geometry([lane])["status"] == "passed"


def test_region_interfaces_preserve_asymmetric_arm_midpoint_and_movement_slots():
    from tactics2d.map.generator.road_segment.interface import build_region_interfaces

    arm = build_arm_section((10.0, 0.0), 0.0, 2, 1)
    left, right = LineString([(0, 1), (1, 1)]), LineString([(0, 0), (1, 0)])
    tags = {"incoming_lane_index": 0, "outgoing_lane_index": 0}
    lanes = [Lane(name, left, right, custom_tags=tags) for name in ("a", "b")]

    records = build_region_interfaces([arm], [["b", "a"]], [["a", "b"]], lanes)

    inward, outward = records["arm_0_in"], records["arm_0_out"]
    np.testing.assert_allclose(inward["point"], [10.0, 4.375], rtol=0, atol=1e-12)
    np.testing.assert_allclose(outward["point"], [10.0, -0.875], rtol=0, atol=1e-12)
    assert inward["lane_groups"] == (("b", "a"), ())
    assert outward["lane_groups"] == (("a", "b"),)


def test_guided_corridor_preserves_direction_and_slots_at_each_join(monkeypatch):
    from tactics2d.map.generator.road_segment.intersection.surface import (
        build_intersection_in_region,
        build_region_movement_geometries,
    )

    model = Intersection()
    original = model.build_movement_geometries

    def short_segments(incoming, outgoing, pairs, **kwargs):
        if (
            np.linalg.norm(np.asarray(incoming["incoming_point"]) - outgoing["outgoing_point"])
            > 11.0
        ):
            raise ValueError("use intermediate interfaces for this test corridor")
        return original(incoming, outgoing, pairs, **kwargs)

    monkeypatch.setattr(model, "build_movement_geometries", short_segments)
    arms = [build_arm_section((0.0, 0.0), np.pi, 2, 2), build_arm_section((30.0, 0.0), 0.0, 2, 2)]
    movements = [
        dict(
            from_arm=0,
            to_arm=1,
            incoming_lane_index=slot,
            outgoing_lane_index=slot,
            min_radius_m=4.0,
            guides=[
                dict(key=x, arm=build_arm_section((x, 0.0), 0.0, 2, 2), lane=slot)
                for x in (10.0, 20.0)
            ],
        )
        for slot in (0, 1)
    ]
    movements.append(dict(movements[0]))  # Two routes may authorize the same slot pair.
    pavement = box(-2.0, -10.0, 32.0, 10.0)
    result = build_intersection_in_region(pavement, arms, movements, model=model)
    geometries = build_region_movement_geometries(pavement, arms, movements, model=model)
    assert len(result.lanes) == 2
    assert inspect_lane_geometry(result.lanes)["status"] == "passed"
    for lane in result.lanes.values():
        points = np.asarray(lane.centerline().coords)
        slot = lane.custom_tags["incoming_lane_index"]
        for actual, expected in zip(
            geometries[0, 1, slot, slot], (points, lane.left_side.coords, lane.right_side.coords)
        ):
            np.testing.assert_array_equal(actual, expected)
        assert np.all(np.diff(points[:, 0]) > 0.0)
        assert np.ptp(points[:, 1]) < 1e-6


@pytest.mark.parametrize("issue", ["centerline", "boundaries", "irreparable"])
def test_region_movement_geometry_retains_lane_repairs(monkeypatch, issue):
    from tactics2d.map.generator.road_segment.intersection.surface import (
        build_intersection_in_region,
        build_region_movement_geometries,
    )

    center = np.array([[0.0, 0.0], [5.0, 0.0], [10.0, 0.0]])
    left, right = center + [0, 1], center - [0, 1]
    if issue == "centerline":
        center[1, 1] = 1.5
    else:
        left[1], right[1] = right[1].copy(), left[1].copy()
        if issue == "irreparable":
            left[-1], right[-1] = left[0], right[0]
    model = Intersection()
    monkeypatch.setattr(
        model, "build_movement_geometries", lambda *a, **kw: {(0, 0): (center, left, right)}
    )
    args = (
        box(-2.0, -5.0, 12.0, 5.0),
        [build_arm_section((0.0, 0.0), np.pi, 1, 1), build_arm_section((10.0, 0.0), 0.0, 1, 1)],
        [
            dict(
                from_arm=0, to_arm=1, incoming_lane_index=0, outgoing_lane_index=0, min_radius_m=4.0
            )
        ],
    )
    if issue == "irreparable":
        for build in (build_intersection_in_region, build_region_movement_geometries):
            with pytest.raises(RuntimeError, match="lane 2 has no feasible boundary candidate"):
                build(*args, model=model)
        return
    lane = build_intersection_in_region(*args, model=model).lanes["2"]
    assert not np.array_equal(lane.centerline().coords, center) or not np.array_equal(
        lane.left_side.coords, left
    )
    geometry = build_region_movement_geometries(*args, model=model)[0, 1, 0, 0]
    for actual, expected in zip(
        geometry, (lane.centerline().coords, lane.left_side.coords, lane.right_side.coords)
    ):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("count", [2, 8, 9, 10, 41])
def test_pavement_checks_reuse_stations_across_different_surfaces(count):
    from tactics2d.map.generator.road_segment.intersection.connector import (
        collect_construction_metrics,
        surface_fits_pavement,
    )

    center = np.linspace([-3.0, 0.0], [3.0, 0.0], count)
    center.setflags(write=False)
    pavement = box(-5, -2, 5, 2)
    gap = pavement.difference(box(-1, -1, 1, 1))
    surface = box(-3, -0.5, 3, 0.5)
    with collect_construction_metrics() as metrics:
        assert not surface_fits_pavement(surface, gap, center)
        assert surface_fits_pavement(surface, pavement, center)
        assert not surface_fits_pavement(surface, gap, center)
    # With endpoints alone, only the complete difference can detect this hole.
    assert metrics.get("certified_pavement_rejections", 0) == (0 if count == 2 else 2)


def test_pavement_rejection_witness_matches_exact_area():
    from shapely.geometry import LineString

    from tactics2d.map.generator.road_segment.intersection.connector import surface_fits_pavement

    rng = np.random.default_rng(37)
    pavement = box(-10.0, -10.0, 10.0, 10.0).difference(box(-2.0, -2.0, 2.0, 2.0))
    for _ in range(200):
        center = np.linspace(rng.uniform(-15.0, 15.0, 2), rng.uniform(-15.0, 15.0, 2), 31)
        surface = LineString(center).buffer(rng.uniform(0.05, 2.0))
        assert surface_fits_pavement(surface, pavement, center) == (
            surface.difference(pavement).area <= 0.01
        )
    # Small tolerated protrusions cannot be rejected by sparse sampling.
    for area in (0.009, 0.011):
        surface = box(9.0, 3.0, 10.0 + area, 4.0)
        center = np.array([[9.5, 3.5], [10.0 + area / 2.0, 3.5]])
        assert surface_fits_pavement(surface, pavement, center) == (area < 0.01)


def test_lane_polygons_align_unequal_boundaries_and_batches():
    from tactics2d.map.generator.road_segment.lane_geometry import lane_polygons

    left = np.array([[0, 1], [2, 1], [5, 1]])
    right = np.array([[0, -1], [5, -1]])
    polygon = lane_polygons(left, right)
    assert polygon.equals(box(0, -1, 5, 1))
    batch = lane_polygons([left, left + 4], [right, right + 4])
    assert batch[0].equals_exact(polygon, 0)
    assert batch[1].equals(box(4, 3, 9, 5))


def test_connector_entrypoints_share_surface_checks_and_nested_metrics():
    import pickle

    from tactics2d.map.generator.road_segment.intersection import (
        connector,
        connector_validation,
        construction_metrics,
    )

    center = np.array([[0.0, 0.0], [5.0, 0.0], [10.0, 0.0]])
    evaluated = connector.evaluate_connector_surface(center, center[0], 0, center[-1], 0, 3.5, 6)
    assert isinstance(evaluated, connector.ConnectorSurface)
    assert evaluated.surface_valid
    assert type(evaluated).__module__ == connector.__name__
    restored = pickle.loads(pickle.dumps(evaluated))
    assert restored.polygon.equals_exact(evaluated.polygon, 0)
    with connector.collect_construction_metrics() as outer:
        with construction_metrics.collect_construction_metrics() as inner:
            assert not connector.surface_fits_pavement(evaluated.polygon, box(20, 0, 21, 1), center)
        assert inner == {"certified_pavement_rejections": 1}
        assert connector_validation.surface_fits_pavement(
            evaluated.polygon, box(-1, -2, 11, 2), center
        )
        assert outer == {}
