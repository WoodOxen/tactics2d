# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Align lane geometry at shared road interfaces."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
from shapely.geometry import LinearRing, LineString, Point, Polygon
from shapely.ops import linemerge, substring

from tactics2d.geometry.polyline import heading_at_arc_length
from tactics2d.map.element import Lane

from .lane_geometry import (
    INTERFACE_PINS_TAG,
    lane_polygons,
    pin_centerline_endpoints,
    pin_lane_centerline,
    set_lane_geometry,
    unit_tangent,
)
from .lane_selection import is_valid_lane_shape, select_centerline_geometry
from .reference_curve import fit_reference_line


def build_lane_interface(point, heading, lane_count, lane_width, speed_limit, flow, lane_ids):
    """Build the canonical DraftMap interface record for single-lane groups."""
    return {
        "point": point,
        "heading": heading,
        "lane_count": lane_count,
        "lane_width": lane_width,
        "speed_limit": speed_limit,
        "flow": flow,
        "lane_groups": tuple((lane_id,) for lane_id in lane_ids),
    }


@dataclass(frozen=True)
class LaneInterfaceSlot:
    """Physical lane slot exposed by a DraftMap interface."""

    index: int
    lane_ids: tuple[str, ...]
    left_point: np.ndarray
    right_point: np.ndarray
    heading: float

    @property
    def center_point(self) -> np.ndarray:
        """Return the center of the lane slot."""
        return 0.5 * (self.left_point + self.right_point)


def _interface_cross_section(interface) -> np.ndarray:
    """Return the canonical boundary points across one interface."""
    point = np.asarray(interface.point, dtype=float)
    normal = np.array([-np.sin(interface.heading), np.cos(interface.heading)])
    offsets = float(interface.lane_width) * (
        0.5 * interface.lane_count - np.arange(interface.lane_count + 1)
    )
    return point + offsets[:, None] * normal


def interface_slots(interface, lanes) -> tuple[LaneInterfaceSlot, ...]:
    """Return physical lane slots for a DraftMap interface."""
    endpoint = 0 if interface.flow == "in" else -1
    boundaries = _interface_cross_section(interface)
    slots = []
    for index, group in enumerate(interface.lane_groups):
        if group:
            lane = lanes[group[0]]
            left_point = np.asarray(lane.left_side.coords[endpoint], dtype=float)
            right_point = np.asarray(lane.right_side.coords[endpoint], dtype=float)
        else:
            left_point = boundaries[index]
            right_point = boundaries[index + 1]
        slots.append(
            LaneInterfaceSlot(
                index=index,
                lane_ids=group,
                left_point=left_point,
                right_point=right_point,
                heading=float(interface.heading),
            )
        )
    return tuple(slots)


def interface_boundary_points(interface, lanes) -> np.ndarray:
    """Return ordered physical boundary points for a DraftMap interface."""
    slots = interface_slots(interface, lanes)
    if not slots:
        return _interface_cross_section(interface)
    return np.asarray([slots[0].left_point, *(slot.right_point for slot in slots)])


def fit_approach_reference(
    points: np.ndarray, interface, *, incoming: bool, road_heading: float
) -> np.ndarray:
    """Fit a C1 road approach to an exact DraftMap interface."""
    points = np.asarray(points, dtype=float)
    if len(points) < 2:
        raise ValueError("approach reference has fewer than two points")
    if incoming:
        start_heading = road_heading
        end_heading = float(interface.heading)
    else:
        start_heading = float(interface.heading)
        end_heading = road_heading
    return fit_reference_line(points[0], start_heading, points[-1], end_heading, step_size=0.1)


def _line_segment(line: LineString, start: float, end: float) -> LineString:
    result = substring(line, start, end)
    if result.geom_type != "LineString":
        return LineString([line.interpolate(start), line.interpolate(end)])
    return result


def align_lane_end(predecessor, successor, max_gap_m: float) -> bool:
    """Move only a predecessor lane end onto a nearby successor lane start."""
    source, target = predecessor, successor
    if any(
        side is None or side.is_empty
        for side in (source.left_side, source.right_side, target.left_side, target.right_side)
    ):
        return False
    source_left = np.asarray(source.left_side.coords, dtype=float).copy()
    source_right = np.asarray(source.right_side.coords, dtype=float).copy()
    target_left = np.asarray(target.left_side.coords, dtype=float)
    target_right = np.asarray(target.right_side.coords, dtype=float)
    if min(map(len, (source_left, source_right, target_left, target_right))) < 2:
        return False
    direct_gap = max(
        float(np.linalg.norm(source_left[-1] - target_left[0])),
        float(np.linalg.norm(source_right[-1] - target_right[0])),
    )
    crossed_gap = max(
        float(np.linalg.norm(source_left[-1] - target_right[0])),
        float(np.linalg.norm(source_right[-1] - target_left[0])),
    )
    if min(direct_gap, crossed_gap) > max_gap_m:
        return False
    if crossed_gap < direct_gap:
        source_left[-1], source_right[-1] = target_right[0], target_left[0]
    else:
        source_left[-1], source_right[-1] = target_left[0], target_right[0]
    if not is_valid_lane_shape(source_left, source_right):
        return False
    target_center = np.asarray(target.centerline().coords)
    tangent = unit_tangent(target_center, at_start=True)
    if tangent is None:
        return False
    source.custom_tags = dict(source.custom_tags or {})
    pins = dict(source.custom_tags.get(INTERFACE_PINS_TAG, {}))
    pins["end"] = (target_center[0].tolist(), tangent.tolist())
    source.custom_tags[INTERFACE_PINS_TAG] = pins
    set_lane_geometry(source, source_left, source_right)
    return True


def clip_lane_boundaries(boundaries, interface_points, *, at_end):
    """Return boundary copies trimmed to two points on a shared interface."""
    width = float(np.linalg.norm(np.asarray(interface_points[0]) - interface_points[1]))
    stations = [
        boundary.project(Point(target)) for boundary, target in zip(boundaries, interface_points)
    ]
    for retreat in (0.0, 0.25 * width, 0.5 * width, width):
        trimmed = []
        for side, station, target in zip(boundaries, stations, interface_points):
            cut = station - retreat if at_end else station + retreat
            if (at_end and not 1e-6 < cut <= side.length) or (
                not at_end and not 0 <= cut < side.length - 1e-6
            ):
                break
            part = substring(side, 0, cut) if at_end else substring(side, cut, side.length)
            points = list(part.coords)
            endpoint = -1 if at_end else 0
            if np.linalg.norm(np.asarray(points[endpoint]) - target) > 1e-6:
                points.append(target) if at_end else points.insert(0, target)
            trimmed.append(LineString(points))
        if len(trimmed) != 2:
            continue
        polygon = Polygon([*trimmed[0].coords, *list(trimmed[1].coords)[::-1]])
        if all(side.is_simple for side in trimmed) and polygon.is_valid and polygon.area > 1e-6:
            return trimmed, retreat
    raise ValueError(
        "approach interface clipping leaves no valid lane within one lane-width retreat"
    )


def align_centerline(centerline, boundaries):
    """Trim a centerline to the midpoints of two boundary cross-sections."""
    left, right = (np.asarray(side) for side in boundaries)
    targets = (left[[0, -1]] + right[[0, -1]]) / 2.0
    start, end = (centerline.project(Point(target)) for target in targets)
    if start >= end:
        raise RuntimeError("road cross-sections consume its offset centerline")
    points = np.asarray(substring(centerline, start, end).coords).copy()
    points[0], points[-1] = targets
    result = LineString(points)
    polygon = lane_polygons(left, right)
    if not result.is_simple or result.difference(polygon.buffer(0.02)).length > 0.01:
        raise RuntimeError("road offset centerline leaves its shared boundaries")
    return result


def offset_centerline(reference_points, offset_m, *, boundaries):
    """Offset a road in metres and meet its constructed cross-sections."""
    line = LineString(reference_points).offset_curve(offset_m, quad_segs=8, join_style="round")
    if line.geom_type == "MultiLineString":
        line = linemerge(line)
    if line.geom_type != "LineString" or not line.is_simple:
        raise RuntimeError("road reference has no continuous offset centerline")
    return align_centerline(line, boundaries)


def clip_lane_to_interface(lane, slot, *, at_end, heading):
    """Clip a lane in place to an interface slot with heading in radians."""

    def cut(line, target):
        station = line.project(Point(target))
        part = substring(line, 0, station) if at_end else substring(line, station, line.length)
        if part.geom_type != "LineString":
            raise RuntimeError(f"planned socket consumes road lane {lane.id_}")
        points = np.asarray(part.coords).copy()
        points[-1 if at_end else 0] = target
        return LineString(points)

    left = cut(lane.left_side, slot.left_point)
    right = cut(lane.right_side, slot.right_point)
    center = cut(lane.centerline(), slot.center_point)
    lane.custom_tags = dict(lane.custom_tags or {})
    pins = dict(lane.custom_tags.get(INTERFACE_PINS_TAG, {}))
    pins["end" if at_end else "start"] = (
        np.asarray(slot.center_point).tolist(),
        [float(np.cos(heading)), float(np.sin(heading))],
    )
    center = LineString(pin_centerline_endpoints(np.asarray(center.coords), pins))
    polygon = Polygon([*left.coords, *list(right.coords)[::-1]])
    if not polygon.is_valid:
        raise RuntimeError(f"planned road interface produces invalid lane {lane.id_}")
    lane.left_side, lane.right_side = left, right
    lane.geometry = polygon.exterior
    lane.custom_tags[INTERFACE_PINS_TAG] = pins
    lane.set_centerline(center)
    if (
        not center.is_simple or not polygon.buffer(1e-6).covers(center)
    ) and not select_centerline_geometry(lane):
        raise RuntimeError(f"planned road interface has no valid centerline for lane {lane.id_}")


def attach_lanes_to_interface(lanes, lane_ids, interface, *, approaching):
    """Clip and connect existing lanes to one named module interface.

    Args:
        lanes (dict[str, Lane]): Existing lanes and lanes exposed by the interface.
        lane_ids (Iterable[str]): Existing lane identifiers to attach.
        interface (_Interface): Target cross-section returned by `DraftMap.interface()`.
        approaching (bool): Set to `True` for lanes ending at an input interface or
            `False` for lanes starting at an output interface.

    Returns:
        matches (tuple): Pairs of the existing lane ID and its tuple of matched interface
            lane IDs, in the order of `lane_ids`.

    Raises:
        ValueError: If the lane and interface slot counts differ or a lane is missing.
        RuntimeError: If clipping cannot produce valid lane geometry.

    This operation mutates the supplied existing lanes and both sides of each
    predecessor/successor relationship.
    """
    from .elements import link_lanes

    lane_ids = tuple(str(lane_id) for lane_id in lane_ids)
    slots = interface_slots(interface, lanes)
    if len(lane_ids) != len(slots):
        raise ValueError(f"Cannot attach {len(lane_ids)} lanes to {len(slots)} interface slots.")
    endpoint = -1 if approaching else 0
    centers = []
    for lane_id in lane_ids:
        lane = lanes[lane_id]
        centerline = lane.centerline()
        if centerline is None or len(centerline.coords) < 2:
            raise ValueError(f"Lane {lane_id!r} has no attachable centerline.")
        centers.append(np.asarray(centerline.coords[endpoint], dtype=float))
    slot_centers = np.asarray([slot.center_point for slot in slots], dtype=float)
    rows, columns = linear_sum_assignment(
        np.linalg.norm(np.asarray(centers)[:, None] - slot_centers[None, :], axis=2)
    )
    attached = []
    for row, column in zip(rows, columns):
        lane_id = lane_ids[int(row)]
        slot = slots[int(column)]
        lane = lanes[lane_id]
        clip_lane_to_interface(
            lane, slot, at_end=bool(approaching), heading=float(interface.heading)
        )
        for interface_lane_id in slot.lane_ids:
            if approaching:
                link_lanes(lane, lanes[interface_lane_id])
            else:
                link_lanes(lanes[interface_lane_id], lane)
        attached.append((lane_id, tuple(slot.lane_ids)))
    return tuple(attached)


def clip_lane_to_adjacent(
    lane, adjacent_lane, *, lane_at_end: bool, adjacent_at_start: bool
) -> float:
    """Clip one lane to the exact boundary of an adjacent lane."""
    target_index = 0 if adjacent_at_start else -1
    sides, retreat = clip_lane_boundaries(
        (lane.left_side, lane.right_side),
        (
            np.asarray(adjacent_lane.left_side.coords[target_index]),
            np.asarray(adjacent_lane.right_side.coords[target_index]),
        ),
        at_end=lane_at_end,
    )
    lane.left_side, lane.right_side = sides
    lane.geometry = LinearRing(
        list(lane.left_side.coords) + list(reversed(list(lane.right_side.coords)))
    )
    lane.custom_tags = dict(lane.custom_tags or {})
    pins = dict(lane.custom_tags.get(INTERFACE_PINS_TAG, {}))
    adjacent_centerline = adjacent_lane.centerline()
    if adjacent_centerline is not None and len(adjacent_centerline.coords) >= 2:
        points = np.asarray(adjacent_centerline.coords, dtype=float)
        first, second = points[:2] if adjacent_at_start else points[-2:]
        tangent = second - first
        norm = float(np.linalg.norm(tangent))
        if norm > 1e-9:
            pins["end" if lane_at_end else "start"] = (
                points[target_index].tolist(),
                (tangent / norm).tolist(),
            )
    lane.custom_tags[INTERFACE_PINS_TAG] = pins
    lane.set_centerline(None)
    pin_lane_centerline(lane, pins)
    surface = Polygon(lane.geometry)
    centerline = lane.centerline()
    if (
        centerline is None
        or not centerline.is_simple
        or not surface.buffer(1e-6).covers(centerline)
    ) and not select_centerline_geometry(lane):
        raise RuntimeError(f"adjacent interface has no valid centerline for lane {lane.id_}")
    return retreat


def project_interface_station(
    reference_line: LineString, interface_point: np.ndarray, *, at_end: bool
) -> float:
    """Project an interface onto its endpoint half of a road, in metres."""
    start, end = (
        (reference_line.length / 2, reference_line.length)
        if at_end
        else (0, reference_line.length / 2)
    )
    return start + float(_line_segment(reference_line, start, end).project(Point(interface_point)))


def _road_side_station(line, station, length_m, at_end):
    return max(0, station - length_m) if at_end else min(line.length, station + length_m)


def fit_road_approach(line: LineString, interface, length_m, *, at_end, station=None):
    """Fit a road approach and return its reference points and road-side heading in radians.

    The source line is in metres. An optional station in metres is the projection
    of the interface on its endpoint half. The road heading uses the closest
    point on the entire source line, including when the reference folds back.
    """
    incoming = interface.flow == "in"
    if line.length <= 1e-9:
        points = np.array(line.coords)
        if incoming != at_end:
            points = points[::-1]
        points[-1 if incoming else 0] = interface.point
    else:
        if station is None:
            station = project_interface_station(line, interface.point, at_end=at_end)
        road_point = line.interpolate(_road_side_station(line, station, length_m, at_end)).coords[0]
        points = (road_point, interface.point) if incoming else (interface.point, road_point)
    road_station = line.project(Point(points[0 if incoming else -1]))
    heading = heading_at_arc_length(line.coords, road_station)
    if incoming != at_end:
        heading += np.pi
    reference = fit_approach_reference(points, interface, incoming=incoming, road_heading=heading)
    return reference, heading


def iter_approach_segments(reference_points, interface_point, lengths_m, at_end=None):
    """Yield tails of the requested lengths in metres from one projected interface."""
    reference_points = np.asarray(reference_points, dtype=float)
    line = LineString(reference_points) if len(reference_points) >= 2 else None
    if line is None or line.length <= 1e-9:
        for _ in lengths_m:
            yield reference_points
        return
    if at_end is None:
        at_end = line.project(Point(interface_point)) >= line.length / 2
    station = project_interface_station(line, interface_point, at_end=at_end)
    for length in lengths_m:
        road_station = _road_side_station(line, station, length, at_end)
        start, end = (road_station, station) if at_end else (station, road_station)
        yield np.asarray(_line_segment(line, start, end).coords, dtype=float)


def extract_approach_segment(reference_points, interface_point, max_length_m, at_end=None):
    """Return an approach tail whose maximum arc length is in metres."""
    return next(iter_approach_segments(reference_points, interface_point, (max_length_m,), at_end))


def build_junction_interfaces(
    normalized_arms: list[dict[str, Any]],
    entering_lane_ids: list[list[str]],
    exiting_lane_ids: list[list[str]],
    module_name: str,
    lanes: list[Lane],
) -> dict[str, dict]:
    """Build named interface records for intersection-style junctions.

    For each arm, creates an inward interface (``arm_{i}_in``) carrying outgoing
    lane ids from the junction's perspective, and an outward interface
    (``arm_{i}_out``) carrying incoming lane ids.

    Args:
        normalized_arms: Arm records with keys ``point``, ``heading_inward``,
            ``heading_outward``, ``incoming_lane_count``, ``outgoing_lane_count``,
            ``lane_width``, ``speed_limit``. The inward interface exposes
            ``incoming_lane_count`` and the outward interface exposes ``outgoing_lane_count``;
            either count can differ from the number of associated connector
            lane ids.
        outgoing_lane_ids: Per-arm list of lane ids that leave the junction
            toward the connected road.
        incoming_lane_ids: Per-arm list of lane ids that enter the junction
            from the connected road.
        module_name: Junction module name, e.g. ``"intersection"`` or
            ``"roundabout"``. Used as the ``kind`` prefix and ``"module"``
            metadata key.

    Returns:
        Interface specifications keyed ``"arm_{i}_in"`` and
        ``"arm_{i}_out"``.

    """
    interfaces: dict[str, dict] = {}
    lanes_by_id = {str(lane.id_): lane for lane in lanes}

    def _slots(lane_ids: list[str], *, flow: str, count: int) -> tuple[tuple[str, ...], ...]:
        index_key = "incoming_lane_index" if flow == "in" else "outgoing_lane_index"
        grouped: list[list[Lane]] = [[] for _ in range(count)]
        for lane_id in lane_ids:
            lane = lanes_by_id[str(lane_id)]
            tags = lane.custom_tags or {}
            if index_key not in tags:
                raise ValueError(f"Lane {lane_id!r} lacks interface slot key {index_key!r}.")
            index = int(tags[index_key])
            if not 0 <= index < count:
                raise ValueError(f"{module_name} {flow} interface has invalid slot {index}.")
            grouped[index].append(lane)
        return tuple(tuple(str(lane.id_) for lane in group) for group in grouped)

    for arm_idx, arm in enumerate(normalized_arms):
        inward_heading = float(arm.get("in_heading", arm["heading_inward"]))
        outward_heading = float(arm.get("out_heading", arm["heading_outward"]))
        divider = np.asarray(arm["point"], dtype=float)
        lane_width = float(arm["lane_width"])
        inward_point = divider - (
            0.5
            * int(arm["incoming_lane_count"])
            * lane_width
            * np.array([-np.sin(inward_heading), np.cos(inward_heading)])
        )
        outward_point = divider - (
            0.5
            * int(arm["outgoing_lane_count"])
            * lane_width
            * np.array([-np.sin(outward_heading), np.cos(outward_heading)])
        )
        inward_groups = _slots(
            entering_lane_ids[arm_idx], flow="in", count=int(arm["incoming_lane_count"])
        )
        outward_groups = _slots(
            exiting_lane_ids[arm_idx], flow="out", count=int(arm["outgoing_lane_count"])
        )

        interfaces[f"arm_{arm_idx}_in"] = {
            "point": inward_point,
            "heading": inward_heading,
            "lane_count": int(arm["incoming_lane_count"]),
            "lane_width": float(arm["lane_width"]),
            "speed_limit": float(arm["speed_limit"]),
            "flow": "in",
            "lane_groups": inward_groups,
        }
        interfaces[f"arm_{arm_idx}_out"] = {
            "point": outward_point,
            "heading": outward_heading,
            "lane_count": int(arm["outgoing_lane_count"]),
            "lane_width": float(arm["lane_width"]),
            "speed_limit": float(arm["speed_limit"]),
            "flow": "out",
            "lane_groups": outward_groups,
        }

    return interfaces


def build_region_interfaces(arms, entering_lane_ids, exiting_lane_ids, lanes):
    """Build junction interfaces around the midpoint of each directional section.

    Arm points and lane widths are in metres, and headings are in radians.
    Movement lane IDs are grouped by physical slot in each named interface.
    """
    normalized = [
        dict(
            point=0.5
            * (
                np.asarray(arm["incoming_point"], dtype=float)
                + np.asarray(arm["outgoing_point"], dtype=float)
            ),
            heading_outward=float(arm["outgoing_heading"]),
            heading_inward=float(arm["incoming_heading"]),
            incoming_lane_count=int(arm["incoming_lane_count"]),
            outgoing_lane_count=int(arm["outgoing_lane_count"]),
            lane_width=float(arm["lane_width"]),
            speed_limit=float(arm["speed_limit"]),
        )
        for arm in arms
    ]
    return build_junction_interfaces(
        normalized, entering_lane_ids, exiting_lane_ids, "intersection", lanes
    )
