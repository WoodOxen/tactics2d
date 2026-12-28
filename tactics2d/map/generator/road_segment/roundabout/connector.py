# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Route roundabout circulation lanes."""

from __future__ import annotations

import copy

import numpy as np

from tactics2d.geometry import polyline, spatial
from tactics2d.interpolator import Bezier
from tactics2d.map.element import Lane, RoadLine
from tactics2d.map.element.map import MapElement
from tactics2d.map.generator.rules.lane_marking_rules import (
    get_roadline_render_kwargs,
    roundabout_marking_token,
)

from ..elements import build_lane_from_boundaries, build_roadline_from_points, link_lanes

_MIN_CONNECTION_ANGLE = np.deg2rad(20.0)
_MAX_CONNECTION_ANGLE = np.deg2rad(60.0)
_CONNECTION_ANGLE_STEP = np.deg2rad(0.5)


def expand_roundabout_routes(result):
    """Duplicate circulation states per entry and stop before the same-arm exit."""
    circulation = {}
    entries = []
    exits = {}
    retained = []
    for lane in result.lanes.values():
        tags = lane.custom_tags or {}
        if tags.get("module") != "roundabout":
            retained.append(lane)
        elif tags.get("type") == "entry":
            entries.append(lane)
            retained.append(lane)
        elif tags.get("type") == "exit":
            exits[lane.id_] = int(tags["arm"])
            retained.append(lane)
        else:
            circulation[lane.id_] = lane
    arms = sorted({int((lane.custom_tags or {})["arm"]) for lane in entries})
    if len(arms) < 2 or not circulation:
        return result

    entry_successors = {
        lane.id_: [successor for successor in lane.successors if successor in circulation]
        for lane in entries
    }
    retained_by_id = {lane.id_: lane for lane in retained}
    circulation_ids = set(circulation)
    for lane in retained:
        lane.predecessors.difference_update(circulation_ids)
        lane.successors.difference_update(circulation_ids)
        lane.left_neighbors.difference_update(circulation_ids)
        lane.right_neighbors.difference_update(circulation_ids)

    next_id = int(result.next_id)
    copies_by_arm = {}
    for origin_arm in arms:
        copies = {}
        for source_id, lane in circulation.items():
            clone = copy.deepcopy(lane)
            clone.id_ = str(next_id)
            next_id += 1
            clone.custom_tags = dict(clone.custom_tags or {})
            clone.custom_tags["route_origin_arm"] = origin_arm
            clone.predecessors = set()
            clone.successors = set()
            clone.left_neighbors = set()
            clone.right_neighbors = set()
            copies[source_id] = clone
            retained.append(clone)
            retained_by_id[clone.id_] = clone
        copies_by_arm[origin_arm] = copies

        for source_id, lane in circulation.items():
            source = copies[source_id]
            tags = lane.custom_tags or {}
            for successor_id in lane.successors:
                if successor_id in circulation:
                    successor_tags = circulation[successor_id].custom_tags or {}
                    closes_origin = (
                        tags.get("type") == "opening"
                        and int(tags.get("arm", -1)) == origin_arm
                        and int(tags.get("opening_part", -1)) == 0
                        and int(successor_tags.get("arm", -2)) == origin_arm
                        and int(successor_tags.get("opening_part", -1)) == 1
                    )
                    if not closes_origin:
                        link_lanes(source, copies[successor_id])
                elif successor_id in exits and exits[successor_id] != origin_arm:
                    link_lanes(source, retained_by_id[successor_id])
            source.left_neighbors.update(
                copies[value].id_ for value in lane.left_neighbors if value in copies
            )
            source.right_neighbors.update(
                copies[value].id_ for value in lane.right_neighbors if value in copies
            )

    for entry in entries:
        arm = int((entry.custom_tags or {})["arm"])
        for successor_id in entry_successors[entry.id_]:
            link_lanes(entry, copies_by_arm[arm][successor_id])
    for lane_id in circulation:
        result.ids.pop(lane_id, None)
    for lane_id in retained_by_id:
        result.ids[lane_id] = MapElement.LANE
    result.lanes = retained_by_id
    result.next_id = next_id
    return result


def _virtual_connection_roadline(id_: int, points: np.ndarray, role: str, side: str) -> RoadLine:
    """Create a non-rendered connector boundary RoadLine for a roundabout arm.

    Virtual roadlines are required by ``Lane.line_ids`` but must not be
    drawn as visible lane markings inside the roundabout ring.  The
    ``type_``/``subtype`` kwargs override the token-derived defaults so the
    roadline is suppressed by renderers that filter on ``type_="virtual"``.

    Args:
        id_: RoadLine id.
        points: Boundary polyline points.
        role: Semantic role tag (e.g. ``"entry_connection_boundary"``).
        side: ``"left"`` or ``"right"``.

    Returns:
        A :class:`RoadLine` with ``type_="virtual"``.
    """
    return build_roadline_from_points(
        id_=id_,
        points=points,
        marking_kwargs=get_roadline_render_kwargs(
            roundabout_marking_token("connection"),
            {"module": "roundabout", "role": role, "side": side},
        ),
        type_="virtual",
        subtype="virtual",
    )


def build_connector_centerline(
    kind: str,
    p_start: np.ndarray,
    h_start: float,
    p_end: np.ndarray,
    h_end: float,
    step_size: float,
) -> np.ndarray:
    """Build the centerline used by an entry or exit connector."""
    chord = float(np.linalg.norm(p_end - p_start))
    if chord < 1e-6:
        return np.vstack([p_start, p_end])

    broad_handle = max(2.0, 0.30 * chord)
    # The yield-line handle must stay short.  Extending it deep into the
    # approach makes the cubic overshoot its turn and then bend back, which is
    # the visible neck-in/S-shape that a normal roundabout entry does not have.
    ring_handle = min(7.0, max(6.0, 0.18 * chord))
    start_handle = broad_handle if kind == "entry" else ring_handle
    end_handle = ring_handle if kind == "entry" else broad_handle
    p1 = p_start + start_handle * spatial.heading_unit(h_start)
    p2 = p_end - end_handle * spatial.heading_unit(h_end)
    return Bezier.get_curve(
        control_points=np.asarray([p_start, p1, p2, p_end]),
        n_interpolation=max(8, int(np.ceil(chord / step_size)) + 1),
        order=3,
    )


def _connection_smoothness(centerline: np.ndarray) -> tuple[float, float, float]:
    """Score reverse bending, excess turning, and the sharpest local turn."""
    deltas = np.diff(centerline, axis=0)
    valid = np.linalg.norm(deltas, axis=1) > 1e-9
    deltas = deltas[valid]
    if len(deltas) < 2:
        return (0.0, 0.0, 0.0)

    headings = np.unwrap(np.arctan2(deltas[:, 1], deltas[:, 0]))
    turns = np.diff(headings)
    net_turn = float(headings[-1] - headings[0])
    desired_sign = float(np.sign(net_turn))
    reverse_turn = float(np.sum(np.abs(turns[turns * desired_sign < -1e-6])))
    excess_turn = float(np.sum(np.abs(turns)) - abs(net_turn))
    peak_turn = float(np.max(np.abs(turns))) if len(turns) else 0.0
    return (reverse_turn, max(0.0, excess_turn), peak_turn)


def adaptive_connection_angle(
    kind: str,
    road_point: np.ndarray,
    road_heading: float,
    ring_point: np.ndarray,
    circulating_heading: float,
    step_size: float,
) -> float:
    """Choose a geometry-specific entry/exit angle without an S-bend."""
    available_alignment = abs(float(spatial.normalize_angle(road_heading - circulating_heading)))
    geometry_target = float(
        np.clip(0.65 * available_alignment, _MIN_CONNECTION_ANGLE, _MAX_CONNECTION_ANGLE)
    )
    candidates = np.arange(
        _MIN_CONNECTION_ANGLE,
        _MAX_CONNECTION_ANGLE + 0.5 * _CONNECTION_ANGLE_STEP,
        _CONNECTION_ANGLE_STEP,
    )
    best_angle = float(candidates[0])
    best_score: tuple[float, float] | None = None
    for angle in candidates:
        if kind == "entry":
            centerline = build_connector_centerline(
                kind,
                road_point,
                road_heading,
                ring_point,
                circulating_heading + float(angle),
                step_size,
            )
        else:
            centerline = build_connector_centerline(
                kind,
                ring_point,
                circulating_heading - float(angle),
                road_point,
                road_heading,
                step_size,
            )
        reverse_turn, excess_turn, peak_turn = _connection_smoothness(centerline)
        target_error = abs(float(angle) - geometry_target)
        score = (2.0 * reverse_turn + excess_turn + 0.75 * target_error, peak_turn)
        if best_score is None or score < best_score:
            best_score = score
            best_angle = float(angle)
    return best_angle


def build_bundle_lane_centerline(
    reference: np.ndarray,
    lateral_offset: float,
    desired_start: np.ndarray,
    desired_end: np.ndarray,
    kind: str,
) -> np.ndarray:
    """Offset one shared connector curve at constant lane spacing."""
    normals = polyline.left_normals(reference)
    centerline = reference + float(lateral_offset) * normals

    if kind == "entry":
        # Numerical endpoint tangents differ slightly from the analytic road
        # heading.  A constant translation makes the road-side endpoint exact
        # while preserving the parallel bundle all the way to the ring.
        centerline += desired_start - centerline[0]
    else:
        # Exit bundles are aligned at their road-side endpoint for the same
        # reason.  Their ring contacts remain staggered along the circulation
        # direction instead of forcing a lane-width pinch.
        centerline += desired_end - centerline[-1]
    return centerline


def build_connector_lane(
    kind: str,
    p_start: np.ndarray,
    h_start: float,
    p_end: np.ndarray,
    h_end: float,
    arm_lane_width: float,
    arm_speed: float,
    speed_limit: float,
    arm_idx: int,
    lane_i: int,
    id_counter: int,
    centerline: np.ndarray,
    start_boundary_points: tuple[np.ndarray, np.ndarray] | None = None,
    end_boundary_points: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[Lane, list[RoadLine], int]:
    """Build one connector lane (entry or exit) between the arm and the ring road.

    Args:
        kind: ``"entry"`` or ``"exit"``.
        p_start: Connector start point.
        h_start: Heading at ``p_start``.
        p_end: Connector end point.
        h_end: Heading at ``p_end``.
        arm_lane_width: Width of a single arm lane in metres.
        arm_speed: Arm speed limit in km/h.
        speed_limit: Ring speed limit in km/h.
        arm_idx: Arm index for tagging.
        lane_i: Lane index within the arm for tagging.
        id_counter: Current element id counter.

    Returns:
        Tuple ``(lane, [left_roadline, right_roadline], updated_id_counter)``.
    """
    centerline = np.asarray(centerline, dtype=float)
    left_pts = polyline.offset(centerline, arm_lane_width / 2.0)
    right_pts = polyline.offset(centerline, -arm_lane_width / 2.0)
    start_normal = spatial.left_normal(h_start)
    end_normal = spatial.left_normal(h_end)
    left_pts[0], right_pts[0] = (
        p_start + arm_lane_width / 2.0 * start_normal,
        p_start - arm_lane_width / 2.0 * start_normal,
    )
    left_pts[-1], right_pts[-1] = (
        p_end + arm_lane_width / 2.0 * end_normal,
        p_end - arm_lane_width / 2.0 * end_normal,
    )
    if start_boundary_points is not None:
        left_pts[0], right_pts[0] = start_boundary_points
    if end_boundary_points is not None:
        left_pts[-1], right_pts[-1] = end_boundary_points

    left_rl = _virtual_connection_roadline(
        id_=id_counter, points=left_pts, role=f"{kind}_connection_boundary", side="left"
    )
    id_counter += 1

    right_rl = _virtual_connection_roadline(
        id_=id_counter, points=right_pts, role=f"{kind}_connection_boundary", side="right"
    )
    id_counter += 1

    lane = build_lane_from_boundaries(
        id_=id_counter,
        left_points=left_pts,
        right_points=right_pts,
        left_roadline_ids=left_rl.id_,
        right_roadline_ids=right_rl.id_,
        speed_limit=min(speed_limit, arm_speed),
        centerline=centerline,
        custom_tags={
            "module": "roundabout",
            "arm": arm_idx,
            "type": kind,
            f"{'incoming' if kind == 'entry' else 'outgoing'}_lane_index": lane_i,
        },
    )
    id_counter += 1

    return lane, [left_rl, right_rl], id_counter
