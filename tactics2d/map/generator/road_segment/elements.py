# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Map-element builders for road segment generators."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
from shapely.geometry import LineString, Polygon

from tactics2d.geometry import polyline
from tactics2d.map.element import Junction, Lane, LaneRelationship, RoadLine
from tactics2d.map.element.lane import link_lanes as link_lanes
from tactics2d.map.generator.rules.lane_marking_rules import get_roadline_render_kwargs

from .lane_selection import select_centerline_geometry, select_hourglass_geometry


def _as_id_list(ids: str | int | Iterable[str | int] | None) -> list[str]:
    """Convert one or more ids to a flat list of strings.

    Args:
        ids: A single id, an iterable of ids, or ``None``.

    Returns:
        List of string ids. Returns ``[]`` when ``ids`` is ``None``.
    """
    if ids is None:
        return []

    if isinstance(ids, (str, int)):
        return [str(ids)]

    return [str(id_) for id_ in ids]


def _as_linestring(points: np.ndarray | LineString) -> LineString:
    """Convert polyline points to a Shapely LineString.

    Args:
        points: Array of shape ``(N, 2)`` or an existing :class:`LineString`.

    Returns:
        A :class:`LineString` instance.

    Raises:
        ValueError: If ``points`` is not a 2-D array with 2 columns, or
            contains fewer than 2 points.
    """
    if isinstance(points, LineString):
        return points

    points = np.asarray(points, dtype=float)

    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f"points must have shape (N, 2), got {points.shape}.")
    if len(points) < 2:
        raise ValueError("points must contain at least two points.")

    return LineString(points)


def build_roadline_from_points(
    id_: str | int,
    points: np.ndarray | LineString,
    marking_kwargs: dict[str, Any] | None = None,
    custom_tags: dict[str, Any] | None = None,
    **roadline_kwargs,
) -> RoadLine:
    """Build a RoadLine from polyline points.

    Args:
        id_: RoadLine id.
        points: Polyline points or an existing LineString.
        marking_kwargs: Keyword arguments from lane-marking rules.
        custom_tags: Extra custom tags merged into marking kwargs.
        roadline_kwargs: Extra RoadLine constructor keyword arguments.

    Returns:
        A RoadLine instance.
    """
    kwargs = dict(marking_kwargs or {})
    kwargs.update(roadline_kwargs)
    kwargs["custom_tags"] = {**kwargs.get("custom_tags", {}), **(custom_tags or {})}

    return RoadLine(id_=str(id_), geometry=_as_linestring(points), **kwargs)


def build_optional_roadline_from_points(
    id_counter: int,
    points: np.ndarray | LineString,
    marking_kwargs: dict[str, Any] | None = None,
    custom_tags: dict[str, Any] | None = None,
    **roadline_kwargs,
) -> tuple[RoadLine | None, int]:
    """Build a RoadLine when enough points exist.

    Args:
        id_counter: Current id counter.
        points: Polyline points or LineString.
        marking_kwargs: Keyword arguments from lane-marking rules.
        custom_tags: Extra custom tags.
        roadline_kwargs: Extra RoadLine constructor keyword arguments.

    Returns:
        A tuple ``(roadline, next_id_counter)``.
    """
    if isinstance(points, LineString):
        num_points = len(points.coords)
    else:
        num_points = len(points)

    if num_points < 2:
        return None, id_counter

    roadline = build_roadline_from_points(
        id_=id_counter,
        points=points,
        marking_kwargs=marking_kwargs,
        custom_tags=custom_tags,
        **roadline_kwargs,
    )

    return roadline, id_counter + 1


def _folded_boundaries(left, right):
    return not left.is_simple or not right.is_simple or left.crosses(right)


def _centerline_leaves_lane(surface, centerline):
    return surface.is_valid and not surface.buffer(1e-6).covers(centerline)


def select_movement_geometry(id_, center, left, right):
    """Return travel-oriented lane arrays with the usual boundary and centerline repairs."""
    lane = build_lane_from_boundaries(id_, left, right, None, None, centerline=center)
    return (
        np.asarray(lane.centerline().coords),
        np.asarray(lane.left_side.coords),
        np.asarray(lane.right_side.coords),
    )


def build_lane_from_boundaries(
    id_: str | int,
    left_points: np.ndarray | LineString,
    right_points: np.ndarray | LineString,
    left_roadline_ids: str | int | Iterable[str | int] | None,
    right_roadline_ids: str | int | Iterable[str | int] | None,
    *,
    speed_limit: float | None = None,
    speed_limit_unit: str = "km/h",
    subtype: str = "road",
    centerline: np.ndarray | LineString | None = None,
    custom_tags: dict[str, Any] | None = None,
    **lane_kwargs,
) -> Lane:
    """Build a Lane from left and right boundary points.

    Args:
        id_: Lane id.
        left_points: Left boundary points or LineString.
        right_points: Right boundary points or LineString.
        left_roadline_ids: RoadLine ids on the left side.
        right_roadline_ids: RoadLine ids on the right side.
        speed_limit: Lane speed limit.
        speed_limit_unit: Speed-limit unit.
        subtype: Lane subtype.
        centerline: Optional travel-oriented XY coordinates in metres or a LineString.
        custom_tags: Lane custom tags.
        lane_kwargs: Extra Lane constructor keyword arguments.

    Returns:
        A Lane instance.
    """
    lane = Lane(
        id_=str(id_),
        left_side=_as_linestring(left_points),
        right_side=_as_linestring(right_points),
        centerline=_as_linestring(centerline) if centerline is not None else None,
        subtype=subtype,
        speed_limit=speed_limit,
        speed_limit_unit=speed_limit_unit,
        line_ids={"left": _as_id_list(left_roadline_ids), "right": _as_id_list(right_roadline_ids)},
        custom_tags=dict(custom_tags or {}),
        **lane_kwargs,
    )
    if _folded_boundaries(lane.left_side, lane.right_side) and not select_hourglass_geometry(lane):
        raise RuntimeError(f"lane {lane.id_} has no feasible boundary candidate")
    if _centerline_leaves_lane(
        Polygon(lane.geometry), lane.centerline()
    ) and not select_centerline_geometry(lane):
        raise RuntimeError(f"lane {lane.id_} has no feasible centerline candidate")
    return lane


def build_lane_with_markings(
    first_id: int,
    left_points: np.ndarray | LineString,
    right_points: np.ndarray | LineString,
    *,
    markings: tuple[dict, dict],
    boundary_tags: tuple[dict, dict],
    speed_limit: float,
    custom_tags: dict[str, Any],
    centerline: np.ndarray | LineString | None = None,
) -> tuple[Lane, list[RoadLine], int]:
    """Build a lane, its left and right roadlines, and return the next free ID.

    Coordinates follow travel in metres and speed is in km/h. Marking styles and
    boundary tags are left-to-right pairs. IDs follow left, right, lane order.
    """
    left_marking, right_marking = markings
    left_tags, right_tags = boundary_tags
    left = build_roadline_from_points(first_id, left_points, left_marking, left_tags)
    right = build_roadline_from_points(first_id + 1, right_points, right_marking, right_tags)
    lane = build_lane_from_boundaries(
        first_id + 2,
        left.geometry,
        right.geometry,
        left.id_,
        right.id_,
        speed_limit=speed_limit,
        centerline=centerline,
        custom_tags=custom_tags,
    )
    return lane, [left, right], first_id + 3


def build_lane_with_virtual_boundaries(
    first_id, left_points, right_points, *, speed_limit, custom_tags, boundary_tags, centerline=None
) -> tuple[Lane, tuple[RoadLine, RoadLine]]:
    """Build a lane and its virtual roadlines in left-to-right order, in metres and km/h."""
    lane, (left, right), _ = build_lane_with_markings(
        first_id,
        left_points,
        right_points,
        markings=(get_roadline_render_kwargs("virtual"),) * 2,
        boundary_tags=boundary_tags,
        speed_limit=speed_limit,
        custom_tags=custom_tags,
        centerline=centerline,
    )
    return lane, (left, right)


def add_ordered_lane_neighbors(
    lanes: list[Lane],
    *,
    left_relationship: LaneRelationship = LaneRelationship.LEFT_NEIGHBOR,
    right_relationship: LaneRelationship = LaneRelationship.RIGHT_NEIGHBOR,
) -> None:
    """Add neighbor relationships for ordered lanes.

    Args:
        lanes: Lanes ordered from left to right in their driving direction.
        left_relationship: Relationship assigned to the previous lane.
        right_relationship: Relationship assigned to the next lane.
    """
    for left, right in zip(lanes, lanes[1:]):
        left.add_related_lane(right.id_, right_relationship)
        right.add_related_lane(left.id_, left_relationship)


def build_parallel_lanes(
    first_id: int,
    boundaries: Sequence[np.ndarray],
    line_ids: Sequence[str | list[str]],
    *,
    speed_limit: float,
    custom_tags: dict[str, Any],
    reverse_neighbors: bool = False,
) -> tuple[list[Lane], int]:
    """Build lanes between adjacent travel-oriented boundaries and return the next ID.

    Boundaries are XY coordinates in metres, with a marking ID or list of IDs per boundary.
    Speed is in km/h. Reverse only neighbor assignment when the backward carriageway
    is numbered from the shared divider, preserving lane indices and interface order.
    """
    lanes = [
        build_lane_from_boundaries(
            first_id + i,
            boundaries[i],
            boundaries[i + 1],
            line_ids[i],
            line_ids[i + 1],
            speed_limit=speed_limit,
            custom_tags={**custom_tags, "lane_index": i},
        )
        for i in range(len(boundaries) - 1)
    ]
    add_ordered_lane_neighbors(lanes[::-1] if reverse_neighbors else lanes)
    return lanes, first_id + len(lanes)


def build_pavement_junction(
    id_: str | int,
    shape_points: list[tuple[float, float]],
    *,
    center: np.ndarray,
    junction_type: str,
    custom_tags: dict[str, Any] | None = None,
) -> Junction:
    """Build a pavement-style Junction used as road surface fill.

    Args:
        id_: Junction id.
        shape_points: Polygon vertices as a list of ``(x, y)`` tuples.
        center: Junction centre ``(x, y)`` in world coordinates.
        junction_type: Semantic junction type (e.g. ``"intersection"``,
            ``"roundabout"``).
        custom_tags: Additional tags merged into the junction.

    Returns:
        A :class:`Junction` instance with type metadata in ``custom_tags``.
    """
    tags = {
        "sumo_id": f"junction_{id_}",
        "type": "road",
        "junction_type": junction_type,
        "sumo_type": "priority",
        "shape": shape_points,
    }

    center = np.asarray(center, dtype=float)
    tags["x"] = str(float(center[0]))
    tags["y"] = str(float(center[1]))

    tags.update(custom_tags or {})

    return Junction(id_=str(id_), custom_tags=tags)


def build_segmented_roadline(
    pts: np.ndarray,
    gap_interval: tuple[float, float] | None,
    marking_kwargs: dict,
    id_counter: int,
    step_size: float,
    custom_tags: dict,
) -> tuple[list[RoadLine], list[str], int]:
    """Build a RoadLine, optionally split around a single gap interval.

    When ``gap_interval`` is ``None`` a single continuous RoadLine is returned.
    When a gap is provided the polyline is split into two segments — one before
    and one after the gap — each built as a separate RoadLine.  Segments shorter
    than ``step_size`` are silently skipped.

    Args:
        pts: Polyline points for the boundary.
        gap_interval: ``(start_s, end_s)`` arc-length range to leave empty, or
            ``None`` for a continuous line.
        marking_kwargs: Marking style dict passed to ``build_roadline_from_points``.
        id_counter: Current id counter; incremented for each created RoadLine.
        step_size: Sampling interval used when slicing segments.
        custom_tags: Extra ``custom_tags`` dict merged into each created RoadLine.

    Returns:
        Tuple of ``(roadlines, roadline_ids, updated_id_counter)``.
    """
    total_length = polyline.arc_length(pts)

    if gap_interval is None:
        t = dict(custom_tags)
        t["dash_offset"] = 0.0
        roadline = build_roadline_from_points(
            id_=id_counter, points=pts, marking_kwargs=marking_kwargs, custom_tags=t
        )
        return [roadline], [roadline.id_], id_counter + 1

    gap_start = float(np.clip(gap_interval[0], 0.0, total_length))
    gap_end = float(np.clip(gap_interval[1], gap_start, total_length))

    roadlines: list[RoadLine] = []
    roadline_ids: list[str] = []

    for seg_start, seg_end in [(0.0, gap_start), (gap_end, total_length)]:
        seg_len = seg_end - seg_start
        if seg_len <= max(step_size, 1e-3):
            continue

        n = max(2, int(seg_len / max(step_size, 1e-3)) + 1)
        seg_pts, _, _ = polyline.sample_uniformly(pts, seg_start, seg_end, n)
        t = dict(custom_tags)
        t["dash_offset"] = float(seg_start)
        roadline = build_roadline_from_points(
            id_=id_counter, points=seg_pts, marking_kwargs=marking_kwargs, custom_tags=t
        )
        id_counter += 1
        roadlines.append(roadline)
        roadline_ids.append(roadline.id_)

    return roadlines, roadline_ids, id_counter
