# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Inspect and validate lane geometry."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from shapely.geometry import LineString, Polygon

from tactics2d.geometry import polyline
from tactics2d.map.element import Map


def _sample(line: LineString, count: int) -> np.ndarray:
    """Sample one polyline at equal arc-length intervals."""
    return polyline.resample(np.asarray(line.coords, dtype=float), count)


def _endpoint_tangents(line: LineString) -> tuple[np.ndarray, np.ndarray] | None:
    """Return normalized start and end tangents for an oriented line."""
    if line.length <= 1e-6:
        return None
    distance = min(1.0, 0.1 * line.length)
    start = np.asarray(line.coords[0], dtype=float)
    end = np.asarray(line.coords[-1], dtype=float)
    start_tangent = np.asarray(line.interpolate(distance).coords[0]) - start
    end_tangent = end - np.asarray(line.interpolate(line.length - distance).coords[0])
    start_norm = np.linalg.norm(start_tangent)
    end_norm = np.linalg.norm(end_tangent)
    if start_norm <= 1e-9 or end_norm <= 1e-9:
        return None
    return start_tangent / start_norm, end_tangent / end_norm


def _has_opposed_direction(first: LineString, second: LineString) -> bool:
    """Return whether two corresponding lines use opposite orientations."""
    return _tangents_are_opposed(_endpoint_tangents(first), _endpoint_tangents(second))


def _tangents_are_opposed(first_tangents, second_tangents) -> bool:
    """Return whether two endpoint-tangent pairs oppose each other."""
    if first_tangents is None or second_tangents is None:
        return False
    agreement = sum(float(np.dot(a, b)) for a, b in zip(first_tangents, second_tangents))
    return agreement < -0.5


def _minimum_radius(points: np.ndarray) -> float | None:
    if len(points) < 3:
        return None
    first = points[1:-1] - points[:-2]
    second = points[2:] - points[1:-1]
    lengths = np.linalg.norm(first, axis=1)
    next_lengths = np.linalg.norm(second, axis=1)
    valid = (lengths > 1e-6) & (next_lengths > 1e-6)
    if not np.any(valid):
        return None
    angles = np.abs(
        np.arctan2(
            first[valid, 0] * second[valid, 1] - first[valid, 1] * second[valid, 0],
            np.sum(first[valid] * second[valid], axis=1),
        )
    )
    curvature = angles / np.maximum(0.5 * (lengths[valid] + next_lengths[valid]), 1e-6)
    maximum = float(np.max(curvature, initial=0.0))
    return None if maximum <= 1e-9 else 1.0 / maximum


def inspect_lane_geometry(map_or_lanes) -> dict:
    """Return geometry issues and measurements for a map or lane collection."""
    issues = []
    measurements = {}
    lanes = map_or_lanes.lanes if isinstance(map_or_lanes, Map) else map_or_lanes
    lane_values = lanes.values() if isinstance(lanes, Mapping) else lanes
    for lane in lane_values:
        reasons = []
        try:
            left = LineString(lane.left_side)
            right = LineString(lane.right_side)
            polygon = Polygon(lane.geometry)
            center = lane.centerline()
            count = max(9, len(left.coords), len(right.coords))
            left_samples = _sample(left, count)
            right_samples = _sample(right, count)
            widths = np.linalg.norm(left_samples - right_samples, axis=1)
            if polygon.is_empty or not polygon.is_valid or polygon.area <= 1e-6:
                reasons.append("invalid polygon")
            if not left.is_simple or not right.is_simple or left.crosses(right):
                reasons.append("self-intersecting boundary")
            left_tangents = _endpoint_tangents(left)
            right_tangents = _endpoint_tangents(right)
            if _tangents_are_opposed(left_tangents, right_tangents):
                reasons.append("opposed boundary direction")
            finite_widths = np.all(np.isfinite(widths))
            starts_collapsed = widths[0] <= 0.1 and widths[-1] > 0.1
            ends_collapsed = widths[-1] <= 0.1 and widths[0] > 0.1
            valid_width = finite_widths and (
                float(np.min(widths)) > 0.1
                or (starts_collapsed and np.all(widths[1:] > 1e-6))
                or (ends_collapsed and np.all(widths[:-1] > 1e-6))
            )
            if not valid_width:
                reasons.append("invalid lane width")
            if center is None or center.is_empty or not center.is_simple:
                reasons.append("invalid centerline")
            elif not polygon.buffer(1e-6).covers(center):
                reasons.append("centerline outside lane")
            center_points = np.asarray(center.coords) if center is not None else np.empty((0, 2))
            center_tangents = _endpoint_tangents(center) if center is not None else None
            if center is not None and (
                _tangents_are_opposed(left_tangents, center_tangents)
                or _tangents_are_opposed(right_tangents, center_tangents)
            ):
                reasons.append("opposed centerline direction")
            measurements[str(lane.id_)] = {
                "minimum_width_m": float(np.min(widths)),
                "maximum_width_m": float(np.max(widths)),
                "minimum_radius_m": _minimum_radius(center_points),
            }
        except (AttributeError, TypeError, ValueError) as error:
            reasons.append(f"geometry unavailable: {error}")
        if reasons:
            issues.append({"lane_id": str(lane.id_), "reasons": reasons})
    return {
        "status": "failed" if issues else "passed",
        "issues": issues,
        "measurements": measurements,
        "summary": {"lane_count": len(measurements), "issue_count": len(issues)},
    }


def validate_lane_geometry(map_or_lanes) -> None:
    """Reject lanes that fail geometry validation."""
    report = inspect_lane_geometry(map_or_lanes)
    if report["issues"]:
        first = report["issues"][0]
        raise RuntimeError(
            f"invalid lane geometry {first['lane_id']}: {', '.join(first['reasons'])}; "
            f"{len(report['issues'])} invalid lanes total"
        )
