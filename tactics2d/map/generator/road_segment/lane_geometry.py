# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Construct lane boundaries, surfaces, and centerlines."""

from __future__ import annotations

import numpy as np
from shapely.geometry import LinearRing, LineString, Polygon

from tactics2d.geometry import polyline

INTERFACE_PINS_TAG = "interface_pins"


def unit_tangent(points: np.ndarray, *, at_start: bool) -> np.ndarray | None:
    """Return a unit endpoint tangent, or ``None`` for a zero segment."""
    delta = points[1] - points[0] if at_start else points[-1] - points[-2]
    norm = float(np.linalg.norm(delta))
    return None if norm < 1e-9 else delta / norm


def pin_centerline_endpoints(centerline_points, endpoint_constraints):
    """Return a centerline copy with constrained endpoint positions and tangents."""
    centerline_points = np.asarray(centerline_points, dtype=float).copy()
    if len(centerline_points) < 4:
        centerline_points = polyline.resample(centerline_points, 4)
    for side, (target, tangent) in endpoint_constraints.items():
        target = np.asarray(target, dtype=float)
        tangent = np.asarray(tangent, dtype=float)
        tangent /= np.linalg.norm(tangent)
        interior = centerline_points[-3] if side == "end" else centerline_points[2]
        direction = target - interior if side == "end" else interior - target
        available = float(np.dot(direction, tangent))
        if available <= 1e-8:
            raise RuntimeError("road centerline has no forward space for its interface tangent")
        handle = min(0.5, 0.5 * available)
        if side == "end":
            centerline_points[-1], centerline_points[-2] = target, target - handle * tangent
        else:
            centerline_points[0], centerline_points[1] = target, target + handle * tangent
    return centerline_points


def pin_lane_centerline(lane, endpoint_constraints) -> None:
    """Pin the current lane centerline in place and invalidate all sampled copies.

    Each start or end constraint gives a point in metres and a tangent direction.
    Float64 tangent arrays are normalized in place. A lane without a centerline is left alone.
    """
    centerline = lane.centerline()
    if centerline is not None:
        points = pin_centerline_endpoints(centerline.coords, endpoint_constraints)
        lane.set_centerline(LineString(points))


def build_lane_surface(left: np.ndarray, right: np.ndarray):
    """Build boundary lines and their enclosed lane surface once."""
    left_line = LineString(left)
    right_line = LineString(right)
    surface = Polygon(np.vstack([left, right[::-1]]))
    return left_line, right_line, surface


def centerline_from_boundaries(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Build a centerline from equal-progress samples of two boundaries."""
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    sample_count = max(len(left), len(right), 5)
    return 0.5 * (polyline.resample(left, sample_count) + polyline.resample(right, sample_count))


def set_lane_geometry(lane, left: np.ndarray, right: np.ndarray) -> None:
    """Assign consistent boundaries, polygon, and centerline to a lane."""
    lane.left_side = LineString(left)
    lane.right_side = LineString(right)
    lane.geometry = LinearRing(np.vstack([left, right[::-1]]))
    centerline = pin_centerline_endpoints(
        centerline_from_boundaries(left, right),
        (lane.custom_tags or {}).get(INTERFACE_PINS_TAG, {}),
    )
    lane.set_centerline(LineString(centerline))
