# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Select locally feasible lane geometry candidates."""

from __future__ import annotations

import numpy as np
from shapely.geometry import LineString, Polygon

from tactics2d.geometry import polyline
from tactics2d.interpolator import Bezier

from .lane_geometry import (
    INTERFACE_PINS_TAG,
    build_lane_surface,
    lane_polygons,
    pin_centerline_endpoints,
    set_lane_geometry,
    unit_tangent,
)


def is_valid_lane_surface(left_line, right_line, surface, *, min_area: float = 1e-6) -> bool:
    """Return whether prepared boundaries enclose a valid lane surface."""
    return bool(
        left_line.is_simple
        and right_line.is_simple
        and not left_line.crosses(right_line)
        and surface.is_simple
        and surface.is_valid
        and surface.area > min_area
    )


def is_valid_lane_shape(left: np.ndarray, right: np.ndarray) -> bool:
    """Return whether two boundaries form a usable lane surface."""
    if len(left) < 2 or len(right) < 2:
        return False
    left_line, right_line, polygon = build_lane_surface(left, right)
    sample_count = max(len(left), len(right))
    samples = (polyline.resample(left, sample_count), polyline.resample(right, sample_count))
    widths = np.linalg.norm(samples[0] - samples[1], axis=1)
    return bool(
        is_valid_lane_surface(left_line, right_line, polygon, min_area=1e-3)
        and np.all(widths > 0.1)
    )


def validate_lane_candidates(lanes) -> None:
    """Reject unusable lane surfaces during candidate construction."""
    issue_count = 0
    first_issue = None
    for lane in lanes:
        reasons = []
        polygon = Polygon(lane.geometry)
        centerline = lane.centerline()
        if polygon.is_empty or not polygon.is_valid or polygon.area <= 1e-6:
            reasons.append("invalid polygon")
        if centerline.is_empty or not centerline.is_simple or centerline.length <= 1e-6:
            reasons.append("invalid centerline")
        if not reasons and not polygon.buffer(1e-6).covers(centerline):
            reasons.append("centerline outside lane")
        if reasons:
            issue_count += 1
            if first_issue is None:
                first_issue = str(lane.id_), reasons
    if first_issue is not None:
        lane_id, reasons = first_issue
        raise RuntimeError(
            f"invalid constructed lane {lane_id}: {', '.join(reasons)}; "
            f"{issue_count} invalid lanes total"
        )


def select_centerline_geometry(lane) -> bool:
    """Select a centerline contained by the lane surface."""
    if lane.left_side is None or lane.right_side is None:
        return False
    polygon = Polygon(lane.geometry)
    centerline = lane.centerline()
    if polygon.is_empty or not polygon.is_valid or centerline is None or centerline.is_empty:
        return False
    if polygon.buffer(1e-6).covers(centerline):
        return True

    left, right = LineString(lane.left_side), LineString(lane.right_side)
    if min(left.length, right.length) <= 1e-6:
        return False
    pairs = []
    for side, opposite in ((left, right), (right, left)):
        count = max(16, int(np.ceil(side.length / 2.0)) + 1)
        for station in np.linspace(0.0, side.length, count):
            point = side.interpolate(float(station))
            opposite_station = opposite.project(point)
            paired = opposite.interpolate(opposite_station)
            progress = 0.5 * (station / side.length + opposite_station / opposite.length)
            pairs.append((progress, np.array([(point.x + paired.x) / 2, (point.y + paired.y) / 2])))
    pairs.sort(key=lambda item: item[0])
    points = []
    for _, point in pairs:
        if not points or np.linalg.norm(point - points[-1]) > 0.05:
            points.append(point)
    if len(points) < 2:
        return False
    points = np.asarray(points)
    points[0] = (np.asarray(left.coords[0]) + np.asarray(right.coords[0])) / 2
    points[-1] = (np.asarray(left.coords[-1]) + np.asarray(right.coords[-1])) / 2
    points = pin_centerline_endpoints(points, (lane.custom_tags or {}).get(INTERFACE_PINS_TAG, {}))
    replacement = LineString(points)
    if (
        not replacement.is_simple
        or replacement.length <= 1e-6
        or not polygon.buffer(1e-6).covers(replacement)
    ):
        return False
    lane.set_centerline(replacement)
    return True


def _interface_tangent(lane, side: str) -> np.ndarray | None:
    pins = (lane.custom_tags or {}).get(INTERFACE_PINS_TAG, {})
    pin = pins.get(side)
    if not pin or len(pin) != 2:
        return None
    tangent = np.asarray(pin[1], dtype=float)
    norm = float(np.linalg.norm(tangent))
    return None if norm < 1e-9 else tangent / norm


def _refit_hourglass_geometry(lane) -> bool:
    """Refit a folded lane while preserving both physical end sockets."""
    if lane.left_side is None or lane.right_side is None:
        return False
    left = np.asarray(lane.left_side.coords, dtype=float)
    right = np.asarray(lane.right_side.coords, dtype=float)
    if len(left) < 2 or len(right) < 2:
        return False

    center = (np.vstack([left[0], left[-1]]) + np.vstack([right[0], right[-1]])) * 0.5
    start_tangent = _interface_tangent(lane, "start")
    end_tangent = _interface_tangent(lane, "end")
    if start_tangent is None:
        start_tangent = unit_tangent(
            np.vstack([(left[0] + right[0]) * 0.5, (left[1] + right[1]) * 0.5]), at_start=True
        )
    if end_tangent is None:
        end_tangent = unit_tangent(
            np.vstack([(left[-2] + right[-2]) * 0.5, (left[-1] + right[-1]) * 0.5]), at_start=True
        )
    chord = center[-1] - center[0]
    chord_length = float(np.linalg.norm(chord))
    if start_tangent is None or end_tangent is None or chord_length < 1e-6:
        return False

    for handle_ratio in (1 / 3, 0.2, 0.1, 0.0):
        handle = chord_length * handle_ratio
        controls = np.asarray(
            [
                [
                    left[0],
                    left[0] + handle * start_tangent,
                    left[-1] - handle * end_tangent,
                    left[-1],
                ],
                [
                    right[0],
                    right[0] + handle * start_tangent,
                    right[-1] - handle * end_tangent,
                    right[-1],
                ],
            ]
        )
        new_left, new_right = Bezier.get_curves(controls, n_interpolation=33)
        if is_valid_lane_shape(new_left, new_right):
            set_lane_geometry(lane, new_left, new_right)
            return True
    return False


def select_hourglass_geometry(lane) -> bool:
    """Select an endpoint-preserving boundary candidate for a folded lane."""
    if lane.left_side is None or lane.right_side is None:
        return False
    left = np.asarray(lane.left_side.coords, dtype=float)
    right = np.asarray(lane.right_side.coords, dtype=float)
    if len(left) < 2 or len(right) < 2:
        return False
    left_line, right_line, surface = build_lane_surface(left, right)
    if is_valid_lane_surface(left_line, right_line, surface):
        return True
    return _refit_hourglass_geometry(lane) or _select_straight_geometry(lane)


def _select_straight_geometry(lane) -> bool:
    """Replace an irreparable fold while preserving both physical end sockets."""
    if lane.left_side is None or lane.right_side is None:
        return False
    left = np.asarray(lane.left_side.coords, dtype=float)
    right = np.asarray(lane.right_side.coords, dtype=float)
    if len(left) < 2 or len(right) < 2:
        return False
    # Some folded offset curves arrive with their terminal side labels already
    # inverted.  The crossed candidate preserves the same physical socket
    # point pair while restoring a non-crossing lane polygon. The seam check
    # classifies that boundary permutation separately from a spatial crack.
    candidates = [
        (np.vstack([left[0], left[-1]]), np.vstack([right[0], right[-1]])),
        (np.vstack([left[0], right[-1]]), np.vstack([right[0], left[-1]])),
    ]
    for new_left, new_right in candidates:
        polygon = lane_polygons(new_left, new_right)
        if (
            polygon.is_valid
            and polygon.is_simple
            and polygon.area > 1e-3
            and not LineString(new_left).crosses(LineString(new_right))
        ):
            set_lane_geometry(lane, new_left, new_right)
            return True
    return False


def classify_lane_role(start_width: float, end_width: float) -> str:
    """Classify a lane's role in a road transition.

    Args:
        start_width: Lane width at the entry end in metres.
        end_width: Lane width at the exit end in metres.

    Returns:
        ``"added"`` if the lane opens from zero width, ``"dropped"`` if it
        closes to zero, or ``"through"`` otherwise.
    """
    eps = 1e-3
    if start_width <= eps and end_width > eps:
        return "added"
    if start_width > eps and end_width <= eps:
        return "dropped"
    return "through"
