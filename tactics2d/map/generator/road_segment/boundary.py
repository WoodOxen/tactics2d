# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Construct ordinary road cross-sections."""

from __future__ import annotations

import numpy as np
from shapely.errors import GEOSException
from shapely.geometry import LineString, Polygon
from shapely.ops import substring

from tactics2d.geometry import polyline
from tactics2d.geometry.polyline import chaikin

from .lane_geometry import pin_centerline_endpoints


def _offset_boundary(points: np.ndarray, line: LineString, distance: float) -> np.ndarray:
    if abs(distance) < 1e-9:
        return np.asarray(points, dtype=float).copy()
    try:
        offset = line.offset_curve(distance, quad_segs=8, join_style="round")
        if offset.geom_type == "LineString" and len(offset.coords) >= 2:
            result = np.asarray(offset.coords, dtype=float)
            forward, reverse = polyline.endpoint_pairing_distances(result, points[0], points[-1])
            return result if forward <= reverse else result[::-1].copy()
    except GEOSException:
        pass
    return polyline.offset(points, distance)


def build_road_boundaries(
    reference_points: np.ndarray,
    forward_lane_count: int,
    backward_lane_count: int,
    *,
    lane_width: float = 3.5,
    retained_interval: tuple[float, float] | None = None,
) -> tuple[np.ndarray, list[np.ndarray], str | None]:
    """Build simple shared lane boundaries from a metre-valued reference.

    The returned repair strategy is ``None`` when the input was retained,
    otherwise it describes simplification or endpoint-to-endpoint fallback.
    A retained interval is measured in metres along the source reference.
    """
    reference, boundaries, repair, _ = build_road_boundaries_with_controls(
        reference_points,
        forward_lane_count,
        backward_lane_count,
        lane_width=lane_width,
        retained_interval=retained_interval,
    )
    return reference, boundaries, repair


def build_road_boundaries_with_controls(
    reference_points: np.ndarray,
    forward_lane_count: int,
    backward_lane_count: int,
    *,
    lane_width: float = 3.5,
    retained_interval: tuple[float, float] | None = None,
) -> tuple[np.ndarray, list[np.ndarray], str | None, np.ndarray | None]:
    """Build road boundaries and expose the selected whole-road repair controls.

    The first three values are the same as in `build_road_boundaries`. The fourth
    gives the selected control points in metres, before Chaikin subdivision, or
    the two endpoints for a straight fallback. It is None for unchanged references
    and retained intervals, whose local repairs cannot replace a whole-road control.
    """

    def candidate_boundaries(
        centerline: np.ndarray, line: LineString, curvature_source: np.ndarray | None = None
    ) -> list[np.ndarray] | None:
        lengths, curvature = polyline.segment_lengths_and_curvatures(
            centerline if curvature_source is None else curvature_source
        )
        if curvature.size:
            if curvature_source is not None:
                stations = np.cumsum(lengths)[:-1]
                curvature = curvature[
                    (stations > retained_interval[0]) & (stations < retained_interval[1])
                ]
            reach = np.where(curvature >= 0, backward_lane_count, forward_lane_count) * lane_width
            if np.any(np.abs(curvature) * reach >= 1):
                return None
        normals = []
        for end, neighbor in ((0, 1), (-1, -2)):
            tangent = centerline[end] - centerline[neighbor]
            norm = float(np.linalg.norm(tangent))
            if norm > 1e-6:
                normal = np.array([-tangent[1], tangent[0]]) / norm
                normals.append((end, -normal if end == 0 else normal))
        result = []
        for boundary_index in range(forward_lane_count + backward_lane_count + 1):
            distance = (boundary_index - forward_lane_count) * lane_width
            boundary = _offset_boundary(centerline, line, distance)
            if len(boundary) < 2:
                return None
            for end, normal in normals:
                boundary[end] = centerline[end] + normal * distance
            boundary_line = LineString(boundary)
            if not boundary_line.is_simple or boundary_line.length < 1e-6:
                return None
            result.append(boundary)
        for index in range(len(result) - 1):
            polygon = Polygon(np.vstack((result[index], result[index + 1][::-1])))
            if not polygon.is_valid or polygon.area <= 1e-6:
                return None
        return result

    original = np.asarray(reference_points, dtype=float)
    base = LineString(original)
    if retained_interval is not None:
        start, end = retained_interval
        # Arc lengths recomputed after interface planning can differ by a few
        # ulps. Tolerate at most 1e-8 m at the outer bounds, not reversed spans.
        if not -1e-8 <= start < end <= base.length + 1e-8:
            raise ValueError("retained road interval must lie within its source reference")
        start, end = max(0.0, start), min(base.length, end)
        if not start < end:
            raise ValueError("retained road interval must have positive length")
        retained = np.asarray(substring(base, start, end).coords)
        retained_line = LineString(retained)
        boundaries = candidate_boundaries(retained, retained_line, curvature_source=original)
        if retained_line.is_simple and boundaries is not None:
            return retained, boundaries, None, None
        deltas = np.diff(retained, axis=0)
        start_tangent = next((delta for delta in deltas if np.linalg.norm(delta) > 1e-9), None)
        end_tangent = next((delta for delta in deltas[::-1] if np.linalg.norm(delta) > 1e-9), None)
        if start_tangent is None or end_tangent is None:
            raise RuntimeError("retained road cannot preserve its planned interfaces")
        pins = {
            "start": (retained[0], start_tangent / np.linalg.norm(start_tangent)),
            "end": (retained[-1], end_tangent / np.linalg.norm(end_tangent)),
        }
        for tolerance in (0.25, 0.5, 1.0, 2.0):
            candidate = np.asarray(
                retained_line.simplify(tolerance, preserve_topology=True).coords, dtype=float
            )
            # Pin added endpoint controls, preserving simplified interior bends.
            candidate = pin_centerline_endpoints(
                np.vstack((candidate[0], candidate, candidate[-1])), pins
            )
            candidate_line = LineString(candidate)
            if retained_line.hausdorff_distance(candidate_line) > 2.0:
                continue
            boundaries = candidate_boundaries(candidate, candidate_line)
            if candidate_line.is_simple and boundaries is not None:
                return candidate, boundaries, f"retained_simplify_{tolerance:g}m", None
        raise RuntimeError("retained road cannot preserve its planned interfaces")
    if base.is_simple:
        boundaries = candidate_boundaries(original, base)
        if boundaries is not None:
            return original, boundaries, None, None
    for tolerance in (0.5, 1.0, 2.0, 4.0, 8.0, 12.0):
        simplified = np.asarray(
            base.simplify(tolerance, preserve_topology=True).coords, dtype=float
        )
        simplified[0], simplified[-1] = original[0], original[-1]
        centerline = chaikin(simplified)
        if len(centerline) < 2:
            continue
        candidate_line = LineString(centerline)
        if not candidate_line.is_simple:
            continue
        boundaries = candidate_boundaries(centerline, candidate_line)
        if boundaries is not None:
            return centerline, boundaries, f"simplify_{tolerance:g}m", simplified
    straight = np.vstack([original[0], original[-1]])
    boundaries = candidate_boundaries(straight, LineString(straight))
    if boundaries is None:
        raise ValueError("road edge cannot form a simple lane cross-section")
    return straight, boundaries, "linearized_reference", straight.copy()


def boundary_offset(boundary_index: int, lane_count: int, lane_width: float) -> float:
    """Return signed lateral offset of a boundary from the road reference line.

    Args:
        boundary_index: 0 = leftmost boundary, ``lane_count`` = rightmost boundary.
        lane_count: Total number of lanes.
        lane_width: Lane width in metres.

    Returns:
        Signed offset in metres (positive = left of the reference line).
    """
    return lane_count * lane_width / 2.0 - boundary_index * lane_width


def apply_lane_side_shift(offsets: list[float], lane_side: str) -> list[float]:
    """Shift boundary offsets so all lanes sit on one side of the centerline.

    When ``lane_side`` is ``"right"`` the leftmost boundary is pinned to zero;
    when ``"left"`` the rightmost boundary is pinned to zero.  ``"center"``
    leaves the symmetric offsets unchanged.

    Args:
        offsets: Boundary offsets sorted left-to-right (most positive to most
            negative).  ``len(offsets) == lane_count + 1``.
        lane_side: ``"center"`` (no shift), ``"left"`` (all lanes left of
            centerline), or ``"right"`` (all lanes right of centerline).

    Returns:
        New offset list with the requested lateral shift applied.  The shift
        preserves relative spacing so the lane widths are unchanged.

    Raises:
        ValueError: If ``lane_side`` is not one of the three valid values.
    """
    if lane_side == "center":
        return list(offsets)

    if lane_side == "right":
        shift = float(offsets[0])
    elif lane_side == "left":
        shift = float(offsets[-1])
    else:
        raise ValueError(f"lane_side must be 'center', 'left', or 'right', got {lane_side!r}")

    return [float(o) - shift for o in offsets]
