# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Polyline geometry utilities."""

from __future__ import annotations

import numpy as np
import shapely
from shapely.geometry import LineString, Point

from .spatial import angle_between, cubic_hermite_points, normalize_angle


def _as_polyline(pts: np.ndarray, min_points: int = 2) -> np.ndarray:
    """Convert input points to a valid 2D polyline array."""
    arr = np.asarray(pts, dtype=float)

    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"pts must have shape (N, 2), got {arr.shape}.")

    if len(arr) < min_points:
        raise ValueError(f"pts must contain at least {min_points} points.")

    return arr


def left_normals(pts: np.ndarray) -> np.ndarray:
    """Return one unit left normal for every polyline point."""
    return _unit_left_normals(_as_polyline(pts, min_points=0))


def _as_xy_paths(pts):
    pts = np.asarray(pts, dtype=float)
    if pts.ndim < 2 or pts.shape[-1] != 2:
        raise ValueError(f"pts must have shape (..., N, 2), got {pts.shape}.")
    return pts


def left_normals_batch(pts: np.ndarray) -> np.ndarray:
    """Compute unit left normals along the point axis of (..., N, 2) polylines."""
    return _unit_left_normals(_as_xy_paths(pts))


def _xy_norm(vectors):
    x, y = vectors[..., 0], vectors[..., 1]
    return np.sqrt(x * x + y * y)


def _unit_left_normals(pts):
    if pts.shape[-2] < 2:
        return np.zeros_like(pts)

    tangents = np.empty_like(pts)
    tangents[..., 1:-1, :] = pts[..., 2:, :] - pts[..., :-2, :]
    tangents[..., 0, :] = pts[..., 1, :] - pts[..., 0, :]
    tangents[..., -1, :] = pts[..., -1, :] - pts[..., -2, :]

    x, y = tangents[..., 0], tangents[..., 1]
    norms = _xy_norm(tangents)
    norms[norms < 1e-12] = 1.0
    normals = np.empty_like(tangents)
    normals[..., 0], normals[..., 1] = -y / norms, x / norms
    return normals


def offset(pts: np.ndarray, offset: float | np.ndarray) -> np.ndarray:
    """Offset a polyline by scalar or pointwise signed distances.

    Positive values are to the left of the polyline direction; negative
    values are to the right. A pointwise offset must have shape ``(N,)``.

    Returns:
        Offset polyline points with shape ``(N, 2)``.

    Raises:
        ValueError: If ``pts`` does not have shape ``(N, 2)`` or contains
            fewer than 2 points.
    """
    pts = _as_polyline(pts)
    distances = np.asarray(offset, dtype=float)
    if distances.ndim == 0:
        return pts + float(distances) * left_normals(pts)
    if distances.shape != (len(pts),):
        raise ValueError(f"pointwise offset must have shape ({len(pts)},), got {distances.shape}.")
    return pts + distances[:, None] * left_normals(pts)


def _segment_lengths(pts):
    return np.linalg.norm(np.diff(pts, axis=0), axis=1)


def _cumulative_lengths(lengths):
    return np.concatenate([[0.0], np.cumsum(lengths)])


def arc_length(pts: np.ndarray) -> float:
    """Return the arc length of a polyline.

    Args:
        pts: Input polyline points with shape ``(N, 2)``. Arrays with fewer
            than 2 points return ``0.0`` without raising.

    Returns:
        Total arc length in the same unit as the coordinate values. Returns
        ``0.0`` for empty or single-point inputs.
    """
    pts = np.asarray(pts, dtype=float)

    if len(pts) < 2:
        return 0.0

    return float(np.sum(_segment_lengths(pts)))


def arc_lengths(pts: np.ndarray) -> np.ndarray:
    """Return cumulative arc-length coordinates of a polyline.

    Args:
        pts: Input polyline points with shape ``(N, 2)``. Empty and
            single-point arrays are handled gracefully.

    Returns:
        Cumulative arc-length array with shape ``(N,)``, starting at ``0.0``.
        Returns an empty array for empty input.
    """
    pts = np.asarray(pts, dtype=float)

    if len(pts) == 0:
        return np.empty(0, dtype=float)

    if len(pts) < 2:
        return np.zeros(len(pts), dtype=float)

    return _cumulative_lengths(_segment_lengths(pts))


def segment_lengths_and_turns(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return segment lengths and signed changes of unwrapped XY heading in radians."""
    delta = np.diff(np.asarray(points, dtype=float), axis=0)
    lengths = np.linalg.norm(delta, axis=1)
    if len(delta) < 2:
        return lengths, lengths[:0]
    headings = np.unwrap(np.arctan2(delta[:, 1], delta[:, 0]))
    return lengths, np.diff(headings)


def segment_lengths_and_curvatures(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return segment lengths (m) and signed interior-vertex curvatures (rad/m).

    For a planar road in meters, divide each unwrapped heading change by the
    mean length of its adjacent segments, floored at 1e-9 m. Keep repeated vertices.
    """
    lengths, turns = segment_lengths_and_turns(points)
    return lengths, turns / np.maximum(0.5 * (lengths[:-1] + lengths[1:]), 1e-9)


def segment_lengths_and_abs_curvatures(
    points: np.ndarray, *, min_spacing: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return lengths (m) and unsigned curvature (rad/m) for (..., N, 2) paths.

    The angle between adjacent segments comes directly from their cross and dot
    products. Clamp the mean segment length to min_spacing meters. Repeated
    vertices are retained. The final axes have N-1 and N-2 entries respectively.
    """
    if not 0 < min_spacing < np.inf:
        raise ValueError("min_spacing must be finite and positive.")
    delta = np.diff(_as_xy_paths(points), axis=-2)
    lengths = _xy_norm(delta)
    first, second = delta[..., :-1, :], delta[..., 1:, :]
    dot = first[..., 0] * second[..., 0] + first[..., 1] * second[..., 1]
    turns = np.abs(np.arctan2(_cross_2d(first, second), dot))
    return lengths, turns / np.maximum(0.5 * (lengths[..., :-1] + lengths[..., 1:]), min_spacing)


def _paired_line_samples(left: LineString, right: LineString, sample_count: int) -> np.ndarray:
    fractions = np.linspace(0.0, 1.0, sample_count)
    return shapely.line_interpolate_point([left, right], fractions[:, None], normalized=True)


def interpolate_centerline(left: LineString, right: LineString, sample_count: int) -> LineString:
    """Average XY positions at equal fractions along two lines with the same orientation.

    The result has ``sample_count`` vertices including both ends. Supply two
    nonempty lines and at least two samples. Elevation is ignored.
    """
    points = _paired_line_samples(left, right, sample_count)
    xy = shapely.get_coordinates(points).reshape(sample_count, 2, 2)
    return LineString((xy[:, 0] + xy[:, 1]) * 0.5)


def sample_line_distances(left: LineString, right: LineString, sample_count: int) -> np.ndarray:
    """Measure XY separation at equal arc-length fractions along two oriented lines.

    Return one distance in coordinate units per sample. For two or more
    samples both endpoints are included. Neither line is reversed.
    """
    points = _paired_line_samples(left, right, sample_count)
    return shapely.distance(points[:, 0], points[:, 1])


def line_heading(line: LineString, s: float) -> float:
    """Return the heading in radians across a 1 m window at an on-line station in meters."""
    ahead = line.interpolate(min(s + 0.5, line.length))
    behind = line.interpolate(max(s - 0.5, 0.0))
    return float(np.arctan2(ahead.y - behind.y, ahead.x - behind.x))


def endpoint_heading(points: np.ndarray, *, at_end: bool = False) -> float:
    """Return the tangent heading at either polyline endpoint."""
    points = _as_polyline(points)
    delta = points[-1] - points[-2] if at_end else points[1] - points[0]
    return float(np.arctan2(delta[1], delta[0]))


def endpoint_pairing_distances(points: np.ndarray, start, end) -> tuple[float, float]:
    """Sum distances to two endpoints in direct and reverse order, in coordinate units."""
    points = np.asarray(points, dtype=float)
    first, last = points[0], points[-1]
    direct = np.linalg.norm(first - start) + np.linalg.norm(last - end)
    reverse = np.linalg.norm(first - end) + np.linalg.norm(last - start)
    return direct, reverse


def remove_repeated_vertices(points: np.ndarray) -> np.ndarray:
    """Copy the first vertex and ends of segments over 1e-7 m from a nonempty metric path."""
    points = np.asarray(points, dtype=float)
    keep = np.r_[True, _segment_lengths(points) > 1e-7]
    return points[keep]


def chaikin(points: np.ndarray, iterations: int = 4) -> np.ndarray:
    """Return an endpoint-preserving Chaikin subdivision."""
    points = np.asarray(points, dtype=float)
    if len(points) < 3 or iterations < 1:
        return points.copy()
    for _ in range(iterations):
        refined = np.empty((2 * len(points), *points.shape[1:]), dtype=points.dtype)
        refined[0], refined[-1] = points[0], points[-1]
        refined[1:-1:2] = 0.75 * points[:-1] + 0.25 * points[1:]
        refined[2:-1:2] = 0.25 * points[:-1] + 0.75 * points[1:]
        points = refined
    return points


def project_arc_length(polyline: np.ndarray, point: np.ndarray) -> float:
    """Project a point onto a polyline and return the arc-length coordinate.

    Args:
        polyline: Input polyline points with shape ``(N, 2)``, ``N >= 2``.
        point: Query point with shape ``(2,)``.

    Returns:
        Arc-length coordinate (``s``) of the closest point on the polyline,
        in the same unit as the coordinate values.

    Raises:
        ValueError: If ``polyline`` does not have shape ``(N, 2)`` or
            contains fewer than 2 points, or if ``point`` shape is not
            ``(2,)``.
    """
    polyline = _as_polyline(polyline)
    point = np.asarray(point, dtype=float)

    if point.shape != (2,):
        raise ValueError(f"point must have shape (2,), got {point.shape}.")

    return float(LineString(polyline).project(Point(float(point[0]), float(point[1]))))


def _interpolate_positions(pts, cumulative_lengths, s_query):
    xs = np.interp(s_query, cumulative_lengths, pts[:, 0])
    ys = np.interp(s_query, cumulative_lengths, pts[:, 1])
    return np.column_stack([xs, ys])


def sample_uniformly(
    pts: np.ndarray, s_start: float, s_end: float, n_samples: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample positions, headings, and right normals uniformly by arc length.

    ``s_start`` and ``s_end`` are clamped to ``[0, total_length]``.
    ``n_samples`` is clamped to at least 2.

    Args:
        pts: Input polyline points with shape ``(N, 2)``, ``N >= 2``.
        s_start: Start arc-length coordinate.
        s_end: End arc-length coordinate. Must be ``>= s_start`` after
            clamping; equal values produce a degenerate single-point
            segment.
        n_samples: Number of output points. Values below 2 are raised to 2.

    Returns:
        positions (np.ndarray): Sampled points with shape `(n_samples, 2)`.
        headings (np.ndarray): Tangent angles in radians with shape `(n_samples,)`.
        right_normals (np.ndarray): Unit right normals with shape `(n_samples, 2)`.

    Raises:
        ValueError: If ``pts`` does not have shape ``(N, 2)`` or contains
            fewer than 2 points.
    """
    pts = _as_polyline(pts)
    cumulative_lengths = arc_lengths(pts)
    total = cumulative_lengths[-1]

    s_start = float(np.clip(s_start, 0.0, total))
    s_end = float(np.clip(s_end, s_start, total))
    n_samples = max(2, int(n_samples))

    s_query = np.linspace(s_start, s_end, n_samples)
    positions = _interpolate_positions(pts, cumulative_lengths, s_query)

    indices = np.searchsorted(cumulative_lengths, s_query, side="right") - 1
    indices = np.clip(indices, 0, len(pts) - 2)
    tangents = pts[indices + 1] - pts[indices]
    tangent_lengths = np.linalg.norm(tangents, axis=1)
    headings = np.zeros(n_samples, dtype=float)
    nonzero = tangent_lengths >= 1e-12
    headings[nonzero] = np.arctan2(tangents[nonzero, 1], tangents[nonzero, 0])

    right_normals = np.column_stack([np.sin(headings), -np.cos(headings)])
    return positions, headings, right_normals


def end_pose(pts: np.ndarray) -> tuple[np.ndarray, float]:
    """Return the end point and tangent heading of a polyline.

    Args:
        pts: Input polyline points with shape ``(N, 2)``, ``N >= 2``.

    Returns:
        A tuple ``(end_point, end_heading)`` where ``end_point`` has shape
        ``(2,)`` and ``end_heading`` is the tangent angle in radians.

    Raises:
        ValueError: If ``pts`` does not have shape ``(N, 2)`` or contains
            fewer than 2 points.
    """
    pts = _as_polyline(pts)

    tangent = pts[-1] - pts[-2]
    if np.linalg.norm(tangent) < 1e-12:
        heading = 0.0
    else:
        heading = float(np.arctan2(tangent[1], tangent[0]))

    return pts[-1].copy(), heading


def curvature_stats(pts: np.ndarray) -> dict[str, float]:
    """Estimate maximum absolute curvature and curvature-rate of a polyline.

    Uses finite-difference heading changes between consecutive segments.
    Returns zero statistics for polylines with fewer than 4 points or fewer
    than 3 non-degenerate segments.

    Args:
        pts: Input polyline points with shape ``(N, 2)``.

    Returns:
        stats (dict[str, float]): Maximum absolute curvature in rad/m
            (`max_abs_curvature`) and maximum absolute curvature change per
            meter in rad/m² (`max_abs_curvature_rate`).
    """
    pts = np.asarray(pts, dtype=float)

    if len(pts) < 4:
        return {"max_abs_curvature": 0.0, "max_abs_curvature_rate": 0.0}

    diffs = np.diff(pts, axis=0)
    ds = np.linalg.norm(diffs, axis=1)

    if int(np.count_nonzero(ds > 1e-9)) < 3:
        return {"max_abs_curvature": 0.0, "max_abs_curvature_rate": 0.0}

    headings = np.arctan2(diffs[:, 1], diffs[:, 0])
    dtheta = np.array(
        [normalize_angle(headings[i + 1] - headings[i]) for i in range(len(headings) - 1)]
    )

    ds_mid = 0.5 * (ds[:-1] + ds[1:])
    ds_mid = np.where(ds_mid < 1e-9, 1e-9, ds_mid)
    curvature = dtheta / ds_mid

    if len(curvature) < 2:
        curvature_rate = np.array([0.0])
    else:
        rate_ds = 0.5 * (ds_mid[:-1] + ds_mid[1:])
        rate_ds = np.where(rate_ds < 1e-9, 1e-9, rate_ds)
        curvature_rate = np.diff(curvature) / rate_ds

    return {
        "max_abs_curvature": float(np.max(np.abs(curvature))),
        "max_abs_curvature_rate": float(np.max(np.abs(curvature_rate))),
    }


def has_self_intersection(pts: np.ndarray) -> bool:
    """Return whether a polyline self-intersects.

    Polylines with fewer than 4 points cannot self-intersect and always
    return ``False``.

    Args:
        pts: Input polyline points with shape ``(N, 2)``.

    Returns:
        ``True`` if any two non-adjacent segments cross each other.
    """
    pts = np.asarray(pts, dtype=float)

    if len(pts) < 4:
        return False

    return not LineString(pts).is_simple


def first_self_intersection_fraction(points: np.ndarray) -> float | None:
    """Return the fraction traveled when the path first crosses a previous segment.

    The fraction measures the second visit to the crossing. Adjacent segments
    (including the ends of a closed ring) and collinear overlaps do not count.
    Return None if there is no crossing or a non-finite vertex makes the
    traveled distance undefined.
    """
    points = _as_polyline(points)
    if not np.isfinite(points).all():
        return None
    # A zero-length step does not separate adjacent segments.
    lengths = _segment_lengths(points)
    moving = lengths > 0
    if moving.sum() < 3:
        return None
    points = points[np.r_[True, moving]]
    lengths = lengths[moving]
    cumulative = _cumulative_lengths(lengths)
    total = float(cumulative[-1])
    if total < 1e-12:
        return None

    steps = np.diff(points, axis=0)
    closed = np.array_equal(points[0], points[-1])
    eps = 1e-10
    for current in range(2, len(steps)):
        start = 1 if closed and current == len(steps) - 1 else 0
        previous = slice(start, current - 1)
        direction = steps[current]
        denominator = _cross_2d(direction, steps[previous])
        # Compare directions independently of segment length.
        valid = np.abs(denominator) > eps * lengths[current] * lengths[previous]
        offsets = points[previous][valid] - points[current]
        # Solve for the fractions along the current and earlier segments.
        t = _cross_2d(offsets, steps[previous][valid]) / denominator[valid]
        u = _cross_2d(offsets, direction) / denominator[valid]
        hits = t[(t >= -eps) & (t <= 1 + eps) & (u >= -eps) & (u <= 1 + eps)]
        if hits.size:
            distance = cumulative[current] + np.clip(hits.min(), 0, 1) * lengths[current]
            return float(distance / total)
    return None


def cut_at_fraction(points: np.ndarray, fraction: float) -> np.ndarray:
    """Cut a polyline at a normalized arc-length fraction."""
    points = _as_polyline(points)
    if fraction <= 0.0:
        return points[:1]
    if fraction >= 1.0:
        return points
    cumulative = arc_lengths(points)
    total = float(cumulative[-1])
    if total < 1e-12:
        return points
    target = fraction * total
    index = int(np.searchsorted(cumulative, target, side="left"))
    ratio = (target - cumulative[index - 1]) / (cumulative[index] - cumulative[index - 1] + 1e-12)
    point = points[index - 1] + ratio * (points[index] - points[index - 1])
    return np.vstack([points[:index], point])


def point_at_arc_length(points: np.ndarray, s: float) -> np.ndarray:
    """Sample one point from a polyline by arc-length coordinate.

    Args:
        points: Polyline points with shape ``(N, 2)``, ``N >= 2``.
        s: Arc-length coordinate. Clamped to ``[0, total_length]``.

    Returns:
        Interpolated point at arc-length ``s`` with shape ``(2,)``.

    Raises:
        ValueError: If ``points`` does not have shape ``(N, 2)`` or contains
            fewer than 2 points.
    """
    positions, _, _ = sample_uniformly(points, s, s, 2)
    return positions[0].copy()


def heading_at_arc_length(points: np.ndarray, s: float) -> tuple[np.ndarray, float]:
    """Sample one point and tangent heading from a polyline by arc-length coordinate.

    Args:
        points: Polyline points with shape ``(N, 2)``, ``N >= 2``.
        s: Arc-length coordinate. Clamped to ``[0, total_arc_length]``.

    Returns:
        Tangent heading in radians at arc-length coordinate ``s``.

    Raises:
        ValueError: If ``points`` does not have shape ``(N, 2)`` or contains
            fewer than 2 points.
    """
    _, headings, _ = sample_uniformly(points, s, s, 2)
    return float(headings[0])


def heading_at_point(points: np.ndarray, point: np.ndarray, *, reverse: bool = False) -> float:
    """Return the tangent heading at the closest point, in radians."""
    heading = heading_at_arc_length(points, project_arc_length(points, point))
    return float(heading + np.pi if reverse else heading)


def resample(points: np.ndarray, n: int) -> np.ndarray:
    """Resample a polyline to exactly ``n`` uniformly spaced points by arc length.

    Args:
        points: Polyline points with shape ``(N, 2)``.
        n: Number of output points. Values ``<= 1`` return the first point
            only.

    Returns:
        Resampled polyline points with shape ``(n, 2)``.  Returns an empty
        array for empty input.
    """
    points = np.asarray(points, dtype=float)

    if len(points) == 0:
        return np.empty((0, 2), dtype=float)
    if len(points) == 1 or n <= 1:
        return points[:1].copy()

    lengths = _segment_lengths(points)
    total = float(np.sum(lengths))
    if total < 1e-9:
        return np.repeat(points[:1], int(n), axis=0)

    points = _as_polyline(points)
    cumulative = _cumulative_lengths(lengths)
    # Match sample_uniformly's endpoint clamp even when sum and cumsum round differently.
    stations = np.linspace(0.0, min(total, cumulative[-1]), max(2, int(n)))
    return _interpolate_positions(points, cumulative, stations)


def _intersection_points(geometry) -> list[Point]:
    """Extract representative points from a Shapely intersection geometry.

    Args:
        geometry: Shapely geometry returned by an intersection operation.

    Returns:
        Representative intersection points.
    """
    if geometry.is_empty:
        return []

    geom_type = geometry.geom_type

    if geom_type == "Point":
        return [geometry]

    if geom_type == "MultiPoint":
        return [point for point in geometry.geoms]

    if geom_type == "LineString":
        coords = list(geometry.coords)
        if len(coords) == 0:
            return []
        return [Point(coords[0]), Point(coords[-1])]

    if geom_type == "MultiLineString":
        points: list[Point] = []
        for line in geometry.geoms:
            coords = list(line.coords)
            if len(coords) > 0:
                points.append(Point(coords[0]))
                points.append(Point(coords[-1]))
        return points

    if geom_type == "GeometryCollection":
        points: list[Point] = []
        for sub_geometry in geometry.geoms:
            points.extend(_intersection_points(sub_geometry))
        return points

    return []


def find_intersection_point(
    line1: LineString, line2: LineString, *, pick: str = "first_on_line1"
) -> Point | None:
    """Find a representative intersection point between two LineStrings.

    Args:
        line1: First Shapely LineString.
        line2: Second Shapely LineString.
        pick: Selection rule controlling which intersection point is
            returned. One of:

            - ``"first_on_line1"``: closest to the start of ``line1``.
            - ``"last_on_line1"``: closest to the end of ``line1``.
            - ``"first_on_line2"``: closest to the start of ``line2``.
            - ``"last_on_line2"``: closest to the end of ``line2``.

            Any other value returns the first intersection found.

    Returns:
        A Shapely :class:`~shapely.geometry.Point` representing the chosen
        intersection, or ``None`` if the lines do not intersect.
    """
    points = _intersection_points(line1.intersection(line2))

    if len(points) == 0:
        return None

    if pick == "first_on_line1":
        return min(points, key=lambda pt: float(line1.project(pt)))
    if pick == "last_on_line1":
        return max(points, key=lambda pt: float(line1.project(pt)))
    if pick == "first_on_line2":
        return min(points, key=lambda pt: float(line2.project(pt)))
    if pick == "last_on_line2":
        return max(points, key=lambda pt: float(line2.project(pt)))

    return points[0]


def cut(line: LineString, pt: Point, keep: str) -> np.ndarray:
    """Cut a Shapely LineString at a point and return one side as a numpy array.

    Args:
        line: Source Shapely :class:`~shapely.geometry.LineString`.
        pt: Cutting point as a Shapely :class:`~shapely.geometry.Point`.
            The nearest projection of ``pt`` onto ``line`` is used as the
            cut location.
        keep: Which side of the cut to return. ``"before"`` returns the
            segment from the start up to the cut; ``"after"`` returns the
            segment from the cut to the end.

    Returns:
        Cut polyline points as an ``(M, 2)`` numpy array. Returns an empty
        ``(0, 2)`` array if ``line`` has no coordinates.

    Raises:
        ValueError: If ``keep`` is not ``"before"`` or ``"after"``.
    """
    if keep not in ("before", "after"):
        raise ValueError("keep must be 'before' or 'after'.")

    coords = np.array(line.coords, dtype=float)
    if len(coords) == 0:
        return np.empty((0, 2), dtype=float)
    if len(coords) == 1:
        return coords.copy()

    dist = float(line.project(pt))

    dists = arc_lengths(coords)

    idx = int(np.searchsorted(dists, dist))
    if idx == 0:
        idx = 1

    pt_coords = np.array([[pt.x, pt.y]], dtype=float)

    if keep == "before":
        return np.vstack([coords[:idx], pt_coords])

    return np.vstack([pt_coords, coords[idx:]])


def smooth_joint(
    prev_tail: np.ndarray, next_head: np.ndarray, kink_angle_threshold_deg: float = 15.0
) -> np.ndarray | None:
    """Return interpolated arc points when two segments meet at a kink.

    ``prev_tail`` is the last *k* points of the previous polyline (k >= 2).
    ``next_head`` is the first *k* points of the next polyline (k >= 2).
    Returns ``None`` when the joint is smooth enough to skip.

    Args:
        prev_tail: Last points of the previous polyline with shape ``(K, 2)``.
        next_head: First points of the next polyline with shape ``(K, 2)``.
        kink_angle_threshold_deg: Angle threshold in degrees above which a
            smoothing arc is inserted. Defaults to 15.0.

    Returns:
        Interpolated arc points with shape ``(M, 2)``, or ``None`` if the
        joint is smooth enough.
    """
    # Degenerate SUMO connector lanes may contain a single point.  They can be
    # concatenated, but do not define a tangent and therefore cannot be
    # smoothed safely.
    if len(prev_tail) < 2 or len(next_head) < 2:
        return None

    p_joint = prev_tail[-1]
    q_joint = next_head[0]

    gap = np.linalg.norm(q_joint - p_joint)
    if gap > 0.5:
        return None

    v_in = p_joint - prev_tail[-2]
    v_out = next_head[1] - q_joint
    norm_in = np.linalg.norm(v_in)
    norm_out = np.linalg.norm(v_out)
    if norm_in < 1e-6 or norm_out < 1e-6:
        return None

    v_in_unit = v_in / norm_in
    v_out_unit = v_out / norm_out

    angle = angle_between(v_in_unit, v_out_unit)
    if angle < np.deg2rad(kink_angle_threshold_deg):
        return None

    arc_len = min(4.0, norm_in, norm_out)
    p_start = p_joint - v_in_unit * arc_len
    p_end = q_joint + v_out_unit * arc_len
    num_points = max(4, int(arc_len / 0.5))
    arc = cubic_hermite_points(
        p_start, v_in_unit * arc_len, p_end, v_out_unit * arc_len, num_points
    )

    mask = (np.linalg.norm(arc - p_joint, axis=1) >= 0.01) & (
        np.linalg.norm(arc - q_joint, axis=1) >= 0.01
    )
    interior = arc[mask]
    return interior if len(interior) >= 2 else None


def concatenate(
    polylines: list[np.ndarray], kink_angle_threshold_deg: float = 15.0
) -> np.ndarray | None:
    """Concatenate multiple polylines with C1-smooth joints.

    When two consecutive polylines meet at a kink (angle > threshold),
    transitional Hermite arc points are inserted to produce a smooth joint.

    Args:
        polylines: Sequence of polyline point arrays, each ``(N_i, 2)``.
        kink_angle_threshold_deg: Angle threshold in degrees. Defaults to 15.0.

    Returns:
        Concatenated polyline points with shape ``(M, 2)``, or ``None`` if
        no valid polylines are provided.
    """
    merged: list[np.ndarray] = []
    for polyline in polylines:
        if polyline is None or len(polyline) == 0:
            continue
        if not merged:
            merged.append(polyline.copy())
            continue

        previous = merged[-1]
        # Endpoint tolerance is a distance. A UTM northing of 5,500,000 m
        # must not turn a gap of several metres into a shared endpoint.
        if np.allclose(previous[-1], polyline[0], rtol=0, atol=1e-8):
            if len(polyline) == 1:
                continue
            n_tail = min(3, len(previous))
            n_head = min(3, len(polyline))
            arc = smooth_joint(previous[-n_tail:], polyline[:n_head], kink_angle_threshold_deg)
            if arc is not None:
                merged.append(arc)
            merged.append(polyline[1:].copy())
        else:
            merged.append(polyline.copy())

    if not merged:
        return None

    return np.vstack(merged)


def signed_distance_to_polyline(
    points: np.ndarray, polyline: np.ndarray, cyclic: bool = False
) -> np.ndarray:
    """Return the signed distance from each point to a polyline.

    Distances are negative on the polyline's left side and positive on its right.

    Args:
        points: Query points with shape ``(N, 2)``. Units are meters.
        polyline: Polyline with shape ``(M, 2)``, ordered along its direction.
        cyclic: Whether the polyline closes on itself, i.e. its last point joins
            its first. Defaults to False.

    Returns:
        Signed distances with shape ``(N,)``.

    Raises:
        ValueError: If the polyline has fewer than two points or contains a
            zero-length segment.
    """

    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f"points must have shape (N, 2), got {points.shape}.")
    line = _as_polyline(polyline)

    starts = line[:-1]
    deltas = line[1:] - starts
    squared = np.sum(deltas * deltas, axis=-1)
    if np.any(squared <= 0.0):
        raise ValueError("polyline contains a zero-length segment.")

    to_point = points[:, np.newaxis, :] - starts[np.newaxis, :, :]
    relative = np.sum(to_point * deltas, axis=-1) / squared
    clamped = np.clip(relative, 0.0, 1.0)
    gap = to_point - clamped[..., np.newaxis] * deltas
    distance = np.linalg.norm(gap, axis=-1)
    side = np.sign(_cross_2d(to_point, deltas))

    # Convex joints inherit the neighboring segment's side.
    padded = np.concatenate([deltas[-1:], deltas, deltas[:1]])
    convex = _cross_2d(padded[:-1], padded[1:]) > 0.0

    side = _resolve_side(side, relative, convex, cyclic)
    nearest = np.argmin(distance, axis=-1)
    rows = np.arange(len(points))
    return np.asarray(side[rows, nearest] * distance[rows, nearest], dtype=float)


def _cross_2d(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return the 2D cross product ``a x b`` along the last axis."""
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _resolve_side(
    side: np.ndarray, relative: np.ndarray, convex: np.ndarray, cyclic: bool
) -> np.ndarray:
    """Fold the neighboring segments' sides into one side per segment."""
    num_segments = side.shape[-1]
    span = np.arange(num_segments)
    if cyclic:
        prior, following = np.roll(span, 1), np.roll(span, -1)
    else:
        prior = np.maximum(span - 1, 0)
        following = np.minimum(span + 1, num_segments - 1)

    # `convex[s]` describes the joint at the start of segment `s`.
    sides_prior = side[:, prior]
    sides_next = side[:, following]
    if_before = np.where(convex[:-1], np.maximum(side, sides_prior), np.minimum(side, sides_prior))
    if_after = np.where(convex[1:], np.maximum(side, sides_next), np.minimum(side, sides_next))

    before = (relative < 0.0) & (prior != span)
    after = (relative > 1.0) & (following != span)
    return np.where(before, if_before, np.where(after, if_after, side))
