# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for the planner-facing semantic map queries."""

from unittest.mock import patch

import numpy as np
import pytest
from shapely.geometry import LineString, Point, Polygon, box

from tactics2d.map.element import Area, Junction, Lane, Map, Regulatory, RoadLine
from tactics2d.map.query import SemanticMapQuery, StopTarget

pytestmark = pytest.mark.map_element

HALF_WIDTH = 1.75


def _lane(lane_id, x, y_start, y_end, **kwargs):
    """Build a lane along +y at ``x`` with its centerline in ``custom_tags``."""
    tags = {"centerline": np.array([[x, y_start], [x, y_end]], dtype=float)}
    tags.update(kwargs.pop("custom_tags", {}))
    return Lane(
        id_=lane_id,
        left_side=LineString([(x + HALF_WIDTH, y_start), (x + HALF_WIDTH, y_end)]),
        right_side=LineString([(x - HALF_WIDTH, y_start), (x - HALF_WIDTH, y_end)]),
        custom_tags=tags,
        **kwargs,
    )


def _lane_x(lane_id, y, x_start, x_end, half_width=HALF_WIDTH):
    """Build a lane along +x at ``y``."""
    return Lane(
        id_=lane_id,
        left_side=LineString([(x_start, y + half_width), (x_end, y + half_width)]),
        right_side=LineString([(x_start, y - half_width), (x_end, y - half_width)]),
        custom_tags={"centerline": np.array([[x_start, y], [x_end, y]], dtype=float)},
    )


def _corridor_map():
    """Lane A feeding into lane B, both running along +y at x = 0."""
    map_ = Map(name="corridor")
    map_.add_lane(_lane("A", 0.0, 0.0, 50.0))
    map_.add_lane(_lane("B", 0.0, 50.0, 100.0))
    map_.lanes["A"].successors = {"B"}
    map_.lanes["B"].predecessors = {"A"}
    return map_


def _cross_map():
    """An eastbound lane and a northbound lane crossing at (50, 0)."""
    map_ = Map(name="cross")
    map_.add_lane(_lane_x("E", 0.0, 0.0, 100.0))
    map_.add_lane(_lane("N", 50.0, -50.0, 50.0))
    return map_


def _traffic_light():
    """A traffic light bound to lane A with a red and a green state."""
    return Regulatory(
        id_="tl1",
        subtype="traffic_light",
        position=(0.0, 40.0),
        custom_tags={
            "lane_id": "A",
            "states": [
                {"time_ms": 1000, "state": "red", "stop_point": (0.0, 42.0)},
                {"time_ms": 5000, "state": "green"},
            ],
        },
    )


def _map_with_regulations():
    """The corridor map plus a traffic light and a stop sign on lane A."""
    map_ = _corridor_map()
    map_.add_regulatory(_traffic_light())
    map_.add_regulatory(
        Regulatory(
            id_="ss1", subtype="stop_sign", position=(0.0, 30.0), custom_tags={"lane_id": "A"}
        )
    )
    return map_


def _junction(lane_ids, junction_id="J"):
    """Build a junction that names ``lane_ids`` through its custom tags."""
    return Junction(id_=junction_id, custom_tags={"lane_ids": lane_ids})


@pytest.mark.parametrize(
    "lane_id, route",
    [
        pytest.param("ghost", None, id="unknown-lane"),
        pytest.param("collapsed", None, id="zero-length-start"),
        pytest.param("A", ["collapsed"], id="zero-length-route"),
    ],
)
def test_reference_path_without_usable_lanes(lane_id, route):
    map_ = _corridor_map()
    map_.add_lane(Lane("collapsed", custom_tags={"centerline": np.zeros((2, 2))}))
    query = SemanticMapQuery(map_)

    assert query.get_reference_path(lane_id, route_lane_ids=route) is None


@pytest.mark.parametrize(
    "lane_id, successors, lookahead, expected",
    [
        pytest.param("B", set(), 3, ("A", "B"), id="end-of-road"),
        pytest.param("B", {"A"}, 3, ("A", "B"), id="cycle"),
        pytest.param("B", {"A"}, 1, ("A",), id="lookahead-limit"),
        pytest.param("A", {"ghost"}, 3, ("A",), id="missing-successor"),
    ],
)
def test_reference_path_lookahead(lane_id, successors, lookahead, expected):
    map_ = _corridor_map()
    map_.lanes[lane_id].successors = successors
    query = SemanticMapQuery(map_)

    path = query.get_reference_path("A", lookahead_lanes=lookahead)

    assert path.lane_ids == expected
    assert path.path.length == pytest.approx(50.0 * len(expected))
    assert path.lane_width == pytest.approx(2 * HALF_WIDTH)
    assert path.path.distance(Point(0.0, 50.0)) == pytest.approx(0.0)


@pytest.mark.parametrize("origin", [(0, 0), (500_000, 4_000_000)])
def test_reference_path_preserves_turn_after_translation(origin):
    road = Map()
    x, y = origin
    road.add_lane(_lane_x("east", y, x, x + 10))
    road.add_lane(_lane("north", x + 12, y, y + 10))
    road.lanes["east"].successors.add("north")
    path = SemanticMapQuery(road).get_reference_path("east").path
    assert path.length == pytest.approx(22.0)
    assert path.interpolate(12).coords[0] == pytest.approx((x + 12, y), rel=0, abs=1e-8)


def test_reference_path_keeps_numeric_and_string_ids_distinct():
    road = Map()
    road.add_lane(_lane("entry", 0, 0, 10))
    for key in ("2", 10, 2):
        road.add_lane(_lane(key, 0, 10, 20))
        road.lanes["entry"].successors.add(key)
    path = SemanticMapQuery(road).get_reference_path("entry")
    assert path.lane_ids == ("entry", 2)


def test_reference_path_skips_forbidden_successors():
    map_ = _corridor_map()
    map_.lanes["B"].subtype = "bicycle_lane"
    map_.add_lane(_lane("C", 0, 50, 80, subtype="road"))
    map_.lanes["A"].successors.update(["C", "missing"])
    query = SemanticMapQuery(map_)

    assert query.passable_lane_ids("car") == {"A", "C"}
    assert query.get_passable_successors("A", "car") == {"C"}
    assert query.get_reference_path("A", participant="car").lane_ids == ("A", "C")
    assert query.get_reference_path("A").lane_ids == ("A", "B")
    assert query.get_reference_path("B", participant="car") is None
    assert map_.lanes["A"].successors == {"B", "C", "missing"}


@pytest.fixture
def route_query():
    map_ = _corridor_map()
    map_.add_lane(_lane("C", 0, 100, 150, subtype="bus_lane"))
    map_.add_lane(_lane("D", 0, 150, 200))
    map_.lanes["B"].successors.add("C")
    map_.lanes["C"].successors.add("D")
    return SemanticMapQuery(map_)


def test_car_route_stops_before_bus_lane(route_query):
    route = ["A", "B", "C", "D"]

    assert route_query.get_reference_path("A", route, participant="car").lane_ids == ("A", "B")
    assert route_query.get_passable_route("C", ["C", "D"], "car") == []
    assert route_query.get_passable_successors("C", "car") == set()


@pytest.mark.parametrize(
    "route, expected",
    [
        pytest.param(["A", "B", "C", "D"], ["A", "B", "C", "D"], id="connected"),
        pytest.param(["A", "unknown", "B"], ["A"], id="unknown-lane"),
        pytest.param(["A", "B", "D"], ["A", "B"], id="disconnected"),
    ],
)
def test_bus_route_requires_continuity(route_query, route, expected):
    assert route_query.get_passable_route("A", route, "bus") == expected


@pytest.fixture
def access_map():
    map_ = Map()
    for i, subtype in enumerate(("bus_lane", "road", "road")):
        map_.add_lane(_lane(i, 3 * i, 0, 50, subtype=subtype))
    map_.lanes[0].right_neighbors.add(1)
    map_.lanes[2].left_neighbors.update([0, 1])
    return map_


def test_lane_change_checks_access_on_both_lanes(access_map):
    query = SemanticMapQuery(access_map)

    assert query.get_passable_neighbors(2, "left", "car") == {1}
    assert query.get_passable_neighbors(2, "left", "bus") == {0, 1}
    change = query.get_lane_change_permission
    assert change(2, "left", participant="car")
    assert not change(2, "left", participant="car", target_lane_id=0)
    assert change(2, "left", participant="bus", target_lane_id=0)
    assert not change(0, "right", participant="car", target_lane_id=1)
    assert not change(2, "right", participant="car", target_lane_id=1)


def test_pose_matching_excludes_forbidden_lanes(access_map):
    candidates = SemanticMapQuery(access_map).passable_lane_ids("car")
    pose = (0, 20, np.pi / 2)

    assert access_map.find_lane_at_pose(*pose, candidate_lane_ids=candidates) == (1, 20)
    matched = access_map.match_lane(
        *pose, preferred_lane_ids=[0], off_route_penalty=10, candidate_lane_ids=candidates
    )
    assert matched == 1
    assert access_map.find_lane_at_pose(*pose, candidate_lane_ids=set()) is None
    assert access_map.match_lane(*pose, candidate_lane_ids=set()) is None


@pytest.mark.parametrize(
    "route, expected, length",
    [
        pytest.param(["A", "ghost", "B"], ("A", "B"), 100.0, id="skip-unknown"),
        pytest.param(["A", "rev"], ("A", "rev"), 150.0, id="join-separated-ends"),
    ],
)
def test_reference_path_from_explicit_route(route, expected, length):
    map_ = _corridor_map()
    map_.add_lane(_lane("rev", 0.0, 100.0, 50.0))
    query = SemanticMapQuery(map_)

    path = query.get_reference_path("A", route_lane_ids=route)

    assert path.lane_ids == expected
    assert path.path.length == pytest.approx(length)
    assert path.path.distance(Point(0.0, 100.0)) == pytest.approx(0.0)


def test_get_lanes_in_region_filters_by_geometry():
    """Lanes with geometry inside the region are listed; others are not."""
    map_ = _corridor_map()
    centerline_only = _lane("C", 0.0, 0.0, 50.0)
    centerline_only.left_side = None
    centerline_only.right_side = None
    centerline_only.geometry = None
    map_.add_lane(centerline_only)
    query = SemanticMapQuery(map_)

    # The region covers lane A and the centerline-only lane C, but not lane B.
    assert query.get_lanes_in_region((-3.0, 3.0, -1.0, 45.0)) == ["A"]
    assert query.get_lanes_in_region((10.0, 20.0, 10.0, 20.0)) == []
    assert query.get_lanes_in_region(box(-3.0, -1.0, 3.0, 45.0)) == ["A"]


def test_get_stop_targets_falls_back_to_the_static_position():
    """Without a red state the light reports its static position and state."""
    query = SemanticMapQuery(_map_with_regulations())

    targets = query.get_stop_targets("A", include_stop_signs=False)

    assert len(targets) == 1
    assert targets[0].point.distance(Point(0.0, 40.0)) == pytest.approx(0.0)
    assert targets[0].state == "green"


@pytest.mark.parametrize(
    "lane_id, y, width",
    [
        pytest.param("A", 30.0, 2 * HALF_WIDTH, id="measured-width"),
        pytest.param("C", 20.0, 3.6, id="default-width"),
    ],
)
def test_stop_line_spans_lane_width(lane_id, y, width):
    map_ = _corridor_map()
    map_.add_lane(Lane("C", custom_tags={"centerline": np.array([[0, 0], [0, 50]])}))
    query = SemanticMapQuery(map_)
    stop_line = query.get_stop_line(lane_id, point=(0.0, y))

    assert stop_line.source_id is None
    assert stop_line.reason is None
    assert stop_line.virtual is True
    ends = [[width / 2, y], [-width / 2, y]]
    np.testing.assert_allclose(stop_line.geometry.coords, ends, atol=1e-9)
    assert query.get_stop_line_geometry(lane_id, point=(0.0, y)).length == pytest.approx(width)


@pytest.mark.parametrize(
    "target, width, y",
    [
        pytest.param(None, 4.0, 30.0, id="mapped-sign"),
        pytest.param(
            StopTarget(lane_id="A", point=Point(0, 25), reason="virtual", source_id="manual"),
            2.0,
            25.0,
            id="manual-target",
        ),
    ],
)
def test_stop_line_target_with_width_override(target, width, y):
    query = SemanticMapQuery(_map_with_regulations())
    stop_line = query.get_stop_line("A", stop_target=target, width=width)

    assert stop_line.geometry.length == pytest.approx(width)
    assert stop_line.geometry.distance(Point(0, y)) == pytest.approx(0.0)
    if target is not None:
        assert stop_line.source_id == "manual"
        assert stop_line.reason == "virtual"


@pytest.mark.parametrize(
    "lane_id, point",
    [
        pytest.param("ghost", None, id="unknown-lane"),
        pytest.param("A", None, id="missing-target"),
        pytest.param("Z", (0.0, 0.0), id="zero-length-centerline"),
    ],
)
def test_stop_line_without_valid_projection(lane_id, point):
    map_ = _corridor_map()
    map_.add_lane(Lane("Z", custom_tags={"centerline": np.zeros((2, 2))}))
    query = SemanticMapQuery(map_)
    assert query.get_stop_line(lane_id, point=point) is None
    assert query.get_stop_line_geometry(lane_id, point=point) is None


@pytest.mark.parametrize("lane_id, side", [(99, "left"), (1, "left"), (0, "left"), (2, "right")])
def test_lane_change_requires_neighbor_on_side(access_map, lane_id, side):
    query = SemanticMapQuery(access_map)
    assert query.get_lane_change_permission(lane_id, side) is False


def test_get_lane_change_permission_rejects_an_unknown_direction():
    """Only the left and right direction spellings are accepted."""
    query = SemanticMapQuery(_corridor_map())

    with pytest.raises(ValueError, match="direction must be"):
        query.get_lane_change_permission("A", "up")


def test_lane_change_without_boundary_rules():
    map_ = _corridor_map()
    map_.lanes["A"].right_neighbors = {"B"}
    map_.lanes["A"].line_ids = {"right": ["r2"]}
    query = SemanticMapQuery(map_)

    assert query.get_lane_change_permission("A", "right") is True

    line = RoadLine("r2", LineString([(0.0, 0.0), (0.0, 50.0)]), subtype="solid")
    map_.add_roadline(line)
    assert query.get_lane_change_permission("A", "right") is False

    # Construction resolves None to a default rule, so clear the rule on the stored line.
    map_.roadlines["r2"].lane_change = None
    assert query.get_lane_change_permission("A", "right") is True


def test_lane_change_uses_local_boundary_segment():
    map_ = _corridor_map()
    map_.lanes["A"].right_neighbors = {"B"}
    map_.lanes["A"].line_ids = {"right": ["outer"]}
    map_.lanes["A"].custom_tags["boundary_segments"] = {
        "right": [{"roadline_id": "closed", "start_s": 0.0, "end_s": 10.0}]
    }
    map_.add_roadline(
        RoadLine(
            id_="closed", geometry=LineString([(0.0, 0.0), (0.0, 10.0)]), lane_change=(False, True)
        )
    )
    map_.add_roadline(
        RoadLine(
            id_="outer", geometry=LineString([(0.0, 0.0), (0.0, 50.0)]), lane_change=(True, True)
        )
    )
    query = SemanticMapQuery(map_)

    assert query.get_lane_change_permission("A", "right", s=5.0) is False
    assert query.get_lane_change_permission("A", "right", s=20.0) is True


def test_is_lane_in_junction_uses_tags_and_subtype():
    """Junction lanes are recognized from tags, subtype or junction membership."""
    map_ = _corridor_map()
    map_.add_lane(_lane("T1", 0.0, 0.0, 50.0, custom_tags={"is_intersection": True}))
    map_.add_lane(_lane("T2", 0.0, 0.0, 50.0, custom_tags={"junction": True}))
    map_.add_lane(_lane("T3", 0.0, 0.0, 50.0, subtype="junction"))
    map_.add_lane(_lane("T4", 0.0, 0.0, 50.0, subtype="Intersection"))
    map_.add_junction(_junction(["A"]))
    query = SemanticMapQuery(map_)

    assert query.is_lane_in_junction("ghost") is False
    assert query.is_lane_in_junction("T1") is True
    assert query.is_lane_in_junction("T2") is True
    assert query.is_lane_in_junction("T3") is True
    assert query.is_lane_in_junction("T4") is True
    assert query.is_lane_in_junction("A") is True
    assert query.is_lane_in_junction("B") is False


def test_get_junction_by_lane_reads_tags_links_and_connections():
    """Every lane named by a junction or its connections resolves back to it."""
    map_ = _corridor_map()
    junction = Junction(
        id_="J",
        lane_links=[("A", "B")],
        connections={"c1": Junction(id_="c1", lane_links=[("C", "D")])},
        custom_tags={
            "lane_ids": ["L1"],
            "incoming_lanes": ["L2"],
            "inside_lanes": ["L3"],
            "outgoing_lanes": None,
        },
    )
    map_.add_junction(junction)
    query = SemanticMapQuery(map_)

    for lane_id in ("A", "B", "C", "D", "L1", "L2", "L3"):
        assert query.get_junction_by_lane(lane_id) is junction
    assert query.get_junction_by_lane("ghost") is None


def test_get_junction_area_prefers_the_junction_shape():
    """A junction carrying a shape reports it as a polygon."""
    map_ = _corridor_map()
    map_.add_junction(
        Junction(
            id_="J", custom_tags={"shape": [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]}
        )
    )
    query = SemanticMapQuery(map_)

    area = query.get_junction_area(junction_id="J")

    assert area.area == pytest.approx(100.0)
    assert query.get_junction_area(junction_id="ghost") is None


@pytest.mark.parametrize(
    "subtype, geometry, overlaps",
    [
        pytest.param("intersection", box(-1, -1, 1, 51), True, id="overlapping"),
        pytest.param("junction", box(20, 20, 30, 30), False, id="disjoint"),
    ],
)
def test_junction_area_fallback_by_lane(subtype, geometry, overlaps):
    map_ = _corridor_map()
    map_.add_junction(_junction(["A"]))
    map_.add_area(Area(id_="area1", geometry=geometry, subtype=subtype))
    query = SemanticMapQuery(map_)

    assert query.get_junction_area() == geometry
    assert query.get_junction_area(lane_id="A") == (geometry if overlaps else None)
    assert query.get_junction_area(lane_id="ghost") is None


def test_crossing_conflict_respects_neighbor_links():
    map_ = _cross_map()
    query = SemanticMapQuery(map_)

    assert query.has_conflict("E", "N") is True
    assert [point.coords[0] for point in query.get_conflict_points("E", "N")] == [(50.0, 0.0)]

    map_.lanes["E"].left_neighbors = {"N"}
    assert query.has_conflict("E", "N") is False
    assert query.has_conflict("N", "E") is False


def test_has_conflict_ignores_a_shallow_crossing_angle():
    """A crossing below the angle threshold does not count as a conflict."""
    map_ = Map(name="shallow")
    map_.add_lane(_lane_x("E", 0.0, 0.0, 100.0))
    shallow = Lane(
        id_="S",
        left_side=LineString([(-HALF_WIDTH, -5.0), (100.0 - HALF_WIDTH, 5.0)]),
        right_side=LineString([(HALF_WIDTH, -5.0), (100.0 + HALF_WIDTH, 5.0)]),
        custom_tags={"centerline": np.array([[0.0, -5.0], [100.0, 5.0]])},
    )
    map_.add_lane(shallow)
    query = SemanticMapQuery(map_)

    assert query.get_conflict_points("E", "S")
    assert query.has_conflict("E", "S") is False
    assert query.has_conflict("E", "S", angle_threshold=np.deg2rad(2.0)) is True


def test_parallel_lanes_conflict_on_overlap():
    map_ = Map(name="overlapping")
    map_.add_lane(_lane_x("E", 0.0, 0.0, 100.0))
    # A wide lane 6 m to the north whose right boundary reaches into lane E's band.
    map_.add_lane(_lane_x("Z", 6.0, 50.0, 150.0, half_width=8.0))
    map_.add_lane(_lane_x("far", 20.0, 50.0, 150.0, half_width=1.0))
    query = SemanticMapQuery(map_)

    assert query.get_conflict_points("E", "Z") == []
    assert query.has_conflict("E", "Z") is True
    assert query.has_conflict("E", "far") is False
    # The lane surfaces overlap, but there is no centerline crossing to report.
    conflicts = query.get_junction_conflicts("E")
    assert [(c.conflict_lane_id, c.points) for c in conflicts] == [("Z", ())]


@pytest.mark.parametrize(
    "first, second",
    [
        pytest.param("N1", "N2", id="missing-centerlines"),
        pytest.param("ghost", "N1", id="unknown-source"),
        pytest.param("E", "ghost", id="unknown-target"),
        pytest.param("P1", "P2", id="parallel-without-boundaries"),
    ],
)
def test_no_conflict_without_usable_geometry(first, second):
    map_ = _cross_map()
    map_.add_lane(Lane("N1"))
    map_.add_lane(Lane("N2"))
    map_.add_lane(Lane("P1", centerline=LineString([(0, 0), (0, 50)])))
    map_.add_lane(Lane("P2", centerline=LineString([(9, 0), (9, 50)])))
    query = SemanticMapQuery(map_)

    assert query.has_conflict(first, second) is False
    assert query.get_conflict_points(first, second) == []


@pytest.mark.parametrize(
    "coords, x_ranges",
    [
        pytest.param([(20, 0), (80, 0)], [(20, 80)], id="overlap"),
        pytest.param([(0, 5), (50, -5), (100, 5)], [(25, 25), (75, 75)], id="double-crossing"),
        pytest.param(
            [(20, 0), (80, 0), (90, 10), (85, 0)], [(20, 80), (85, 85)], id="overlap-and-point"
        ),
    ],
)
def test_conflict_points_by_intersection(coords, x_ranges):
    map_ = Map()
    map_.add_lane(Lane("base", centerline=LineString([(0, 0), (100, 0)])))
    map_.add_lane(Lane("other", centerline=LineString(coords)))
    query = SemanticMapQuery(map_)

    points = query.get_conflict_points("base", "other")
    # Each overlap contributes one representative point anywhere along the shared segment.
    assert len(points) == len(x_ranges)
    for point, (left, right) in zip(sorted(points, key=lambda p: p.x), x_ranges):
        assert point.y == pytest.approx(0.0)
        assert left <= point.x <= right


def test_junction_conflict_candidates():
    query = SemanticMapQuery(_cross_map())

    # Reuse the same intersection for both the heading test and the returned points.
    with patch.object(
        LineString, "intersection", autospec=True, side_effect=LineString.intersection
    ) as intersection:
        conflicts = query.get_junction_conflicts("E")
        intersection.assert_called_once()

    assert [(conflict.lane_id, conflict.conflict_lane_id) for conflict in conflicts] == [("E", "N")]
    assert [point.coords[0] for point in conflicts[0].points] == [(50.0, 0.0)]
    assert query.get_junction_conflicts("E", candidate_lane_ids=["E", "ghost"]) == []
    assert query.get_conflict_lanes("E") == ["N"]
    assert query.get_conflict_lanes("E", candidate_lane_ids=[]) == []


def test_points_from_geometry_ignores_unsupported_geometry():
    """An area-like geometry contributes no representative point."""
    query = SemanticMapQuery(_corridor_map())

    assert query._points_from_geometry(Polygon([(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)])) == []
