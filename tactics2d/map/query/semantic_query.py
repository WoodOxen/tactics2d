# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Planner-facing semantic queries derived from Tactics2D maps."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
from shapely.geometry import GeometryCollection, LineString, MultiPoint, Point, Polygon, box

from tactics2d.geometry import frenet, polyline
from tactics2d.map.element import Map, Regulatory
from tactics2d.map.element.lane import _lane_id_key

_MOTOR_LANES = {
    "lane",
    "road",
    "driving",
    "bidirectional",
    "highway",
    "entry",
    "exit",
    "onramp",
    "offramp",
    "connectingramp",
    "sliplane",
    "play_street",
}
_LANE_ACCESS = {
    "car": _MOTOR_LANES,
    "bus": _MOTOR_LANES | {"bus", "bus_lane"},
    "emergency": _MOTOR_LANES | {"bus", "bus_lane", "emergency_lane"},
    "bicycle": {
        "lane",
        "road",
        "driving",
        "bidirectional",
        "exit",
        "play_street",
        "bicycle_lane",
        "biking",
        "shared_walkway",
    },
    "pedestrian": {
        "exit",
        "play_street",
        "walkway",
        "walking",
        "sidewalk",
        "shared_walkway",
        "crosswalk",
        "stairs",
    },
}

# Lanelet2 participant names and OSM access keys, most specific first.
_PARTICIPANT_NAMES = {
    "car": ("vehicle:car", "car", "vehicle"),
    "bus": ("vehicle:bus", "bus", "vehicle"),
    "emergency": ("vehicle:emergency", "emergency", "vehicle"),
    "bicycle": ("bicycle", "cyclist"),
    "pedestrian": ("pedestrian",),
}
_ACCESS_KEYS = {
    "car": ("motorcar", "motor_vehicle", "vehicle", "access"),
    "bus": ("bus", "psv", "motor_vehicle", "vehicle", "access"),
    "emergency": ("emergency", "motor_vehicle", "vehicle", "access"),
    "bicycle": ("bicycle", "vehicle", "access"),
    "pedestrian": ("foot", "access"),
}


@dataclass(frozen=True)
class StopTarget:
    """A planner-facing stop target projected from map regulatory elements."""

    lane_id: str
    point: Point
    reason: str
    source_id: str
    state: str | None = None


@dataclass(frozen=True)
class StopLine:
    """A planner-facing stop line, usually inferred from a stop target."""

    lane_id: str
    geometry: LineString
    source_id: str | None = None
    reason: str | None = None
    virtual: bool = True


@dataclass(frozen=True)
class LaneConflict:
    """A conflict relation between two lanes inferred for planners."""

    lane_id: str | int
    conflict_lane_id: str | int
    points: tuple[Point, ...]
    inferred: bool = True
    source: str = "geometry"


def _covers_s(segment: dict, s: float) -> bool:
    """Check a local lane interval, allowing either endpoint to be exclusive."""
    start = float(segment.get("start_s", -np.inf))
    end = float(segment.get("end_s", np.inf))
    return start <= s <= end and s != segment.get("exclusive_s")


class SemanticMapQuery:
    """High-level map semantics inferred from lanes, junctions, and geometry."""

    def __init__(self, map_: Map):
        self.map = map_

    def can_pass(
        self, lane_id: str | int, participant: str | None = None, *, s: float | None = None
    ) -> bool:
        """Check lane access for a car, bus, emergency vehicle, bicycle or pedestrian.

        Explicit participant and access tags take precedence over the lane's
        inferred participants and subtype. With a distance `s` in metres along
        the lane's travel direction, check access at that position. Otherwise
        require access throughout the lane. With no participant, only require
        the lane to exist. This query does not change the map's topology.
        """
        if participant is not None and participant not in _LANE_ACCESS:
            raise ValueError(f"Unknown routing participant {participant!r}.")
        lane = self.map.lanes.get(lane_id)
        if lane is None:
            return False
        if participant is None:
            return True

        tags = lane.custom_tags or {}
        names = _PARTICIPANT_NAMES[participant]
        # Lanelet2 participant tags replace the default set of permitted users.
        if any(key.startswith("participant:") for key in tags):
            for name in names:
                key = f"participant:{name}"
                if key in tags:
                    return tags[key] in ("yes", True)
            return False
        for key in _ACCESS_KEYS[participant]:
            if key in tags:
                return tags[key] in ("yes", "designated", "permissive", True)
        if "access_segments" in tags:
            rules = [
                segment["participants"]
                for segment in tags["access_segments"]
                if s is None or _covers_s(segment, s)
            ]
            if any(rule is not None and participant not in rule for rule in rules):
                return False
            # An unregulated interval still requires the default lane access.
            if rules and None not in rules:
                return True
        if lane.inferred_participants is not None:
            return any(name in lane.inferred_participants for name in names)
        if lane.subtype is None:
            return True
        if lane.subtype == "lane_connector":
            return self._inherits_access(lane, participant)
        return lane.subtype.lower() in _LANE_ACCESS[participant]

    def _inherits_access(self, lane, participant):
        return all(
            self.can_pass(other, participant)
            for other in lane.predecessors | lane.successors
            if other in self.map.lanes and self.map.lanes[other].subtype != "lane_connector"
        )

    def inherited_participants(self, lane_id: str | int) -> list[str]:
        """Return the routing classes allowed by a connector's approaches and exits.

        This is the fallback access policy. Explicit rules on the connector itself
        still take precedence when checking a participant with `can_pass`.
        """
        lane = self.map.lanes[lane_id]
        return [name for name in _LANE_ACCESS if self._inherits_access(lane, name)]

    def passable_lane_ids(self, participant: str | None = None) -> set[str | int]:
        """Return lane IDs eligible for matching or routing on the current map."""
        return {lane_id for lane_id in self.map.lanes if self.can_pass(lane_id, participant)}

    def get_passable_successors(
        self, lane_id: str | int, participant: str | None = None
    ) -> set[str | int]:
        """Check both lanes and any restriction on the connecting movement."""
        if not self.can_pass(lane_id, participant):
            return set()
        lane = self.map.lanes[lane_id]
        permissions = (lane.custom_tags or {}).get("successor_participants", {})
        return {
            target
            for target in lane.successors
            if self.can_pass(target, participant)
            and (
                participant is None
                or target not in permissions
                or participant in permissions[target]
            )
        }

    def get_passable_route(
        self,
        lane_id: str | int,
        route_lane_ids: Iterable[str | int],
        participant: str | None = None,
    ) -> list[str | int]:
        """Follow a longitudinal route hint from the current lane up to its first gap.

        The hint may include the current lane. A lane change requires a separate
        maneuver, so a parallel centerline cannot extend the forward path.
        """
        if not self.can_pass(lane_id, participant):
            return []
        route = [lane_id]
        for target in route_lane_ids:
            if target == route[-1]:
                continue
            if target not in self.get_passable_successors(route[-1], participant):
                break
            route.append(target)
        return route

    def get_reference_path(
        self,
        lane_id: str | int,
        route_lane_ids: Sequence[str | int] | None = None,
        lookahead_lanes: int = 3,
        *,
        participant: str | None = None,
    ) -> frenet.ReferencePath | None:
        """Concatenate lane centerlines, optionally enforcing access and continuity.

        With a participant, an inaccessible starting lane returns None and an
        explicit route stops before the first missing or forbidden transition.
        Without a participant, an explicit sequence joins all known lanes in
        the given order, even across gaps. Automatic lookahead breaks ties by
        lane ID, with integers before strings.
        """
        if not self.can_pass(lane_id, participant):
            return None

        if route_lane_ids is None:
            lane_ids = [lane_id]
            while len(lane_ids) < max(1, lookahead_lanes):
                successors = self.get_passable_successors(lane_ids[-1], participant)
                next_lane_id = min(successors, key=_lane_id_key, default=None)
                if next_lane_id is None or next_lane_id in lane_ids:
                    break
                lane_ids.append(next_lane_id)
        elif participant is not None:
            lane_ids = self.get_passable_route(lane_id, route_lane_ids, participant)
        else:
            lane_ids = [candidate for candidate in route_lane_ids if candidate in self.map.lanes]

        centerlines = [self.map.lanes[candidate].centerline() for candidate in lane_ids]
        path = self._concatenate_lines(centerlines)
        if path is None:
            return None
        width = self.map.lanes[lane_id].get_width()
        return frenet.ReferencePath(path=path, lane_ids=tuple(lane_ids), lane_width=width)

    def get_lanes_in_region(self, region: tuple[float, float, float, float] | Polygon):
        """Return lane ids whose geometry intersects a region."""

        geometry = (
            box(region[0], region[2], region[1], region[3]) if isinstance(region, tuple) else region
        )
        lane_ids = []
        for lane_id, lane in self.map.lanes.items():
            if lane.geometry is not None and lane.geometry.intersects(geometry):
                lane_ids.append(lane_id)
        return lane_ids

    def get_traffic_light_for_lane(self, lane_id: str) -> Regulatory | None:
        """Return the traffic-light regulatory element bound to a lane."""

        for regulation in self.map.regulations.values():
            if regulation.is_traffic_light() and regulation.applies_to_lane(lane_id):
                return regulation
        return None

    def get_traffic_light_state(self, lane_id: str, time_ms: int | None = None):
        """Return the traffic-light state record nearest to ``time_ms``."""

        regulation = self.get_traffic_light_for_lane(lane_id)
        if regulation is None:
            return None
        return regulation.state_at(time_ms)

    def get_stop_signs(self, lane_id: str | None = None) -> list[Regulatory]:
        """Return stop signs, optionally filtered by lane id."""

        stop_signs = []
        for regulation in self.map.regulations.values():
            if regulation.is_stop_sign() and (
                lane_id is None or regulation.applies_to_lane(lane_id)
            ):
                stop_signs.append(regulation)
        return stop_signs

    def get_stop_targets(
        self,
        lane_id: str,
        time_ms: int | None = None,
        include_stop_signs: bool = True,
        include_traffic_lights: bool = True,
    ) -> list[StopTarget]:
        """Return stop signs and traffic lights as targets with Shapely point geometry."""

        targets = []
        if include_stop_signs:
            for stop_sign in self.get_stop_signs(lane_id):
                if stop_sign.position is not None:
                    targets.append(
                        StopTarget(
                            lane_id=lane_id,
                            point=Point(stop_sign.position),
                            reason="stop_sign",
                            source_id=stop_sign.id_,
                        )
                    )

        if include_traffic_lights:
            regulation = self.get_traffic_light_for_lane(lane_id)
            state_record = self.get_traffic_light_state(lane_id, time_ms)
            point = regulation.stop_point_at(time_ms) if regulation is not None else None
            state = state_record.get("state") if state_record is not None else None
            if regulation is not None and point is not None:
                targets.append(
                    StopTarget(
                        lane_id=lane_id,
                        point=point,
                        reason="traffic_light",
                        source_id=regulation.id_,
                        state=state,
                    )
                )
        return targets

    def get_lane_change_permission(
        self,
        lane_id: str | int,
        direction: str,
        s: float | None = None,
        *,
        participant: str | None = None,
        target_lane_id: str | int | None = None,
    ) -> bool:
        """Check lane access and boundary markings for a change in the given direction.

        With no target, at least one accessible neighbor must exist. With no
        longitudinal position `s` in metres, all known boundary segments must
        permit the maneuver.
        """
        allowed = self.get_passable_neighbors(lane_id, direction, participant, s=s)
        return bool(allowed) if target_lane_id is None else target_lane_id in allowed

    def get_passable_neighbors(
        self,
        lane_id: str | int,
        direction: str,
        participant: str | None = None,
        *,
        s: float | None = None,
    ) -> set[str | int]:
        """Return reachable neighbors on one side, checking lane access and markings.

        Pass the distance `s` in metres along the source lane to check a local
        crossing. Without `s`, all known segments on the side must allow it.
        """
        if not self.can_pass(lane_id, participant, s=s):
            return set()
        lane = self.map.lanes[lane_id]
        direction = direction.lower()
        if direction in {"left", "lcl"}:
            neighbors = lane.left_neighbors
            side = "left"
            lane_change_index = 1
        elif direction in {"right", "lcr"}:
            neighbors = lane.right_neighbors
            side = "right"
            lane_change_index = 0
        else:
            raise ValueError("direction must be 'left'/'lcl' or 'right'/'lcr'.")

        if not neighbors:
            return set()

        tags = lane.custom_tags or {}
        allowed = tags.get("lane_change_participants", {}).get(side)
        if participant is not None and allowed is not None and participant not in allowed:
            return set()
        reversed_ids = tags.get("reversed_roadline_ids", ())
        for roadline_id in self._boundary_roadline_ids(lane, side, s):
            roadline = self.map.roadlines.get(roadline_id)
            if roadline is None or roadline.lane_change is None:
                continue
            index = 1 - lane_change_index if roadline_id in reversed_ids else lane_change_index
            if not roadline.lane_change[index]:
                return set()
        accessible = set()
        for target in neighbors:
            target_s = None
            other = self.map.lanes.get(target)
            if (
                participant is not None
                and s is not None
                and other is not None
                and (other.custom_tags or {}).get("access_segments")
            ):
                # Adjacent curved lanes may have different lengths.
                target_s = other.centerline().project(lane.centerline().interpolate(s))
            if self.can_pass(target, participant, s=target_s):
                accessible.add(target)
        return accessible

    def is_lane_in_junction(self, lane_id: str) -> bool:
        """Return whether a lane is marked or inferred as junction-related."""

        lane = self.map.lanes.get(lane_id)
        if lane is None:
            return False

        tags = lane.custom_tags or {}
        if bool(tags.get("is_intersection")) or bool(tags.get("junction")):
            return True
        subtype = (lane.subtype or "").lower()
        if "junction" in subtype or "intersection" in subtype:
            return True
        return self.get_junction_by_lane(lane_id) is not None

    def get_junction_area(self, junction_id: str | None = None, lane_id: str | None = None):
        """Return an available junction/intersection polygon."""

        junction = None
        if junction_id is not None:
            junction = self.map.junctions.get(junction_id)
        elif lane_id is not None:
            junction = self.get_junction_by_lane(lane_id)

        if junction is not None:
            shape = (junction.custom_tags or {}).get("shape")
            if shape:
                return Polygon(shape)

        for area in self.map.areas.values():
            subtype = (area.subtype or "").lower()
            if "junction" in subtype or "intersection" in subtype:
                lane = self.map.lanes.get(lane_id) if lane_id is not None else None
                if lane_id is None or (
                    lane is not None
                    and lane.geometry is not None
                    and area.geometry.intersects(lane.geometry)
                ):
                    return area.geometry
        return None

    def get_junction_by_lane(self, lane_id: str):
        """Return the first junction containing a lane, if one is available."""

        for junction in self.map.junctions.values():
            if lane_id in self._junction_lane_ids(junction):
                return junction
        return None

    def get_conflict_lanes(
        self,
        lane_id: str | int,
        candidate_lane_ids: Iterable[str | int] | None = None,
        angle_threshold: float = np.deg2rad(20.0),
    ) -> list[str | int]:
        """Infer lanes whose centerlines geometrically conflict with a lane."""

        return [
            conflict.conflict_lane_id
            for conflict in self.get_junction_conflicts(
                lane_id, candidate_lane_ids=candidate_lane_ids, angle_threshold=angle_threshold
            )
        ]

    def get_junction_conflicts(
        self,
        lane_id: str | int,
        candidate_lane_ids: Iterable[str | int] | None = None,
        angle_threshold: float = np.deg2rad(20.0),
    ) -> list[LaneConflict]:
        """Infer planner-facing lane conflicts from geometry and topology."""

        conflicts = []
        candidates = candidate_lane_ids if candidate_lane_ids is not None else self.map.lanes.keys()
        for other_lane_id in candidates:
            if other_lane_id == lane_id:
                continue
            conflict = self._lane_conflict(lane_id, other_lane_id, angle_threshold)
            if conflict is not None:
                conflicts.append(conflict)
        return conflicts

    def has_conflict(
        self, lane_id_a: str | int, lane_id_b: str | int, angle_threshold: float = np.deg2rad(20.0)
    ) -> bool:
        """Return whether two lanes have crossing or overlapping drive paths."""

        return self._lane_conflict(lane_id_a, lane_id_b, angle_threshold) is not None

    def _lane_conflict(
        self, lane_id_a: str | int, lane_id_b: str | int, angle_threshold: float
    ) -> LaneConflict | None:
        if self._are_directly_connected(lane_id_a, lane_id_b):
            return None

        line_a = self._lane_centerline(lane_id_a)
        line_b = self._lane_centerline(lane_id_b)
        if line_a is None or line_b is None:
            return None

        intersection = line_a.intersection(line_b)
        if intersection.is_empty:
            # Overlapping lane surfaces need not have a centerline crossing.
            area_a = self.map.lanes[lane_id_a].geometry
            area_b = self.map.lanes[lane_id_b].geometry
            if area_a is None or area_b is None or not area_a.intersects(area_b):
                return None
            return LaneConflict(lane_id_a, lane_id_b, ())

        conflict_points = tuple(self._points_from_geometry(intersection))
        if not conflict_points:
            return LaneConflict(lane_id_a, lane_id_b, ())

        for point in conflict_points:
            heading_a = polyline.line_heading(line_a, line_a.project(point))
            heading_b = polyline.line_heading(line_b, line_b.project(point))
            angle = abs(np.arctan2(np.sin(heading_a - heading_b), np.cos(heading_a - heading_b)))
            if angle_threshold <= angle <= np.pi - angle_threshold:
                return LaneConflict(lane_id_a, lane_id_b, conflict_points)
        return None

    def get_conflict_points(self, lane_id_a: str | int, lane_id_b: str | int) -> list[Point]:
        """Return geometric conflict points between two lane centerlines."""

        line_a = self._lane_centerline(lane_id_a)
        line_b = self._lane_centerline(lane_id_b)
        if line_a is None or line_b is None:
            return []

        intersection = line_a.intersection(line_b)
        return self._points_from_geometry(intersection)

    def get_stop_line(
        self,
        lane_id: str,
        stop_target: StopTarget | None = None,
        point: Point | tuple[float, float] | None = None,
        width: float | None = None,
    ) -> StopLine | None:
        """Build a virtual stop line perpendicular to a lane centerline."""

        lane = self.map.lanes.get(lane_id)
        if lane is None:
            return None

        target_point = point
        if target_point is None and stop_target is not None:
            target_point = stop_target.point
        if target_point is None:
            targets = self.get_stop_targets(lane_id)
            if not targets:
                return None
            target_point = targets[0].point

        projection = lane.project_point(target_point)
        if projection is None:
            return None
        line_width = float(width if width is not None else lane.get_width(default=3.6))
        half_width = line_width / 2.0
        normal = np.array([-np.sin(projection.heading), np.cos(projection.heading)])
        center = np.array([projection.point.x, projection.point.y])
        start = center - normal * half_width
        end = center + normal * half_width
        return StopLine(
            lane_id=lane_id,
            geometry=LineString([tuple(start), tuple(end)]),
            source_id=stop_target.source_id if stop_target is not None else None,
            reason=stop_target.reason if stop_target is not None else None,
            virtual=True,
        )

    def get_stop_line_geometry(
        self,
        lane_id: str,
        stop_target: StopTarget | None = None,
        point: Point | tuple[float, float] | None = None,
        width: float | None = None,
    ) -> LineString | None:
        """Build a virtual stop-line geometry perpendicular to a lane centerline."""

        stop_line = self.get_stop_line(
            lane_id=lane_id, stop_target=stop_target, point=point, width=width
        )
        return stop_line.geometry if stop_line is not None else None

    def _lane_centerline(self, lane_id: str | int) -> LineString | None:
        lane = self.map.lanes.get(lane_id)
        return lane.centerline() if lane is not None else None

    def _concatenate_lines(self, lines: Sequence[LineString | None]) -> LineString | None:
        coords = []
        for line in lines:
            if line is None or line.length <= 0.0:
                continue
            line_coords = list(line.coords)
            if not coords:
                coords.extend(line_coords)
            # A joint's tolerance is in metres, independent of the map origin.
            elif np.allclose(coords[-1], line_coords[0], rtol=0.0, atol=1e-8):
                coords.extend(line_coords[1:])
            else:
                coords.extend(line_coords)
        return LineString(coords) if len(coords) >= 2 else None

    def _boundary_roadline_ids(self, lane, side: str, s: float | None) -> list[str | int]:
        tags = lane.custom_tags or {}
        segments = tags.get("boundary_segments", {}).get(side, [])
        if s is not None and segments:
            matched = [segment["roadline_id"] for segment in segments if _covers_s(segment, s)]
            if matched:
                return matched
        # Only side-specific IDs identify a boundary for this maneuver.
        ids = list(lane.line_ids[side]) if lane.line_ids and side in lane.line_ids else []
        if s is None and segments:
            ids = list(dict.fromkeys(ids + [segment["roadline_id"] for segment in segments]))
        return ids

    def _are_directly_connected(self, lane_id_a: str | int, lane_id_b: str | int) -> bool:
        lane_a = self.map.lanes.get(lane_id_a)
        lane_b = self.map.lanes.get(lane_id_b)
        if lane_a is None or lane_b is None:
            return False
        return (
            lane_id_b in lane_a.successors
            or lane_id_b in lane_a.predecessors
            or lane_id_b in lane_a.left_neighbors
            or lane_id_b in lane_a.right_neighbors
            or lane_id_a in lane_b.successors
            or lane_id_a in lane_b.predecessors
            or lane_id_a in lane_b.left_neighbors
            or lane_id_a in lane_b.right_neighbors
        )

    def _junction_lane_ids(self, junction) -> set:
        lane_ids = set()
        tags = junction.custom_tags or {}
        for key in ("lane_ids", "incoming_lanes", "inside_lanes", "outgoing_lanes"):
            lane_ids.update(tags.get(key, []) or [])
        for from_lane_id, to_lane_id in junction.lane_links:
            lane_ids.add(from_lane_id)
            lane_ids.add(to_lane_id)
        for connection in junction.connections.values():
            lane_ids.update(self._junction_lane_ids(connection))
        return lane_ids

    def _points_from_geometry(self, geometry) -> list[Point]:
        if geometry.is_empty:
            return []
        if isinstance(geometry, Point):
            return [geometry]
        if isinstance(geometry, MultiPoint):
            return list(geometry.geoms)
        if isinstance(geometry, LineString):
            coords = list(geometry.coords)
            if not coords:
                return []
            return [Point(coords[len(coords) // 2])]
        if isinstance(geometry, GeometryCollection):
            points = []
            for sub_geometry in geometry.geoms:
                points.extend(self._points_from_geometry(sub_geometry))
            return points
        return []
