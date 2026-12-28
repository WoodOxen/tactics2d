# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Screen intersection connector candidates."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from itertools import product
from typing import NamedTuple

import numpy as np
from shapely import area, covers, difference, is_simple, is_valid, linestrings
from shapely import points as geometry_points
from shapely import polygons
from shapely.geometry import LineString, Polygon, box

from tactics2d.geometry import polyline, spatial
from tactics2d.interpolator import Bezier, Dubins

from ..lane_geometry import build_lane_surface
from ..lane_selection import is_valid_lane_surface
from ..reference_curve import connect_bezier, connect_fillet, fit_reference_line
from .construction_cache import construction_cache

_metrics = ContextVar("intersection_construction_metrics", default=None)


class ConnectorSurface(NamedTuple):
    """Hold one evaluated connector and its reusable surface."""

    centerline: np.ndarray
    left: np.ndarray | None
    right: np.ndarray | None
    polygon: Polygon | None
    centerline_valid: bool
    curvature_excess: float
    surface_valid: bool

    @property
    def geometry(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return the evaluated centerline and boundaries."""
        if self.left is None or self.right is None:
            raise ValueError("intersection bundle connector centerline is invalid")
        return self.centerline, self.left, self.right


@contextmanager
def collect_construction_metrics():
    """Collect connector-search counters for one construction request."""
    metrics = {}
    token = _metrics.set(metrics)
    try:
        yield metrics
    finally:
        _metrics.reset(token)


def _record_construction_metric(name: str, value: int = 1) -> None:
    """Add a connector-search counter when collection is active."""
    metrics = _metrics.get()
    if metrics is not None:
        metrics[name] = metrics.get(name, 0) + value


# Enumeration order breaks exact score ties. The fallback grid omits
# every pair already evaluated in the primary cubic grid.
_PRIMARY = tuple(product((0.18, 0.25, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7), repeat=2))
_FACTORS = (0.12, 0.18, 0.25, 0.35, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 2.0, 2.5, 3.0, 4.0)
_FULL = tuple(product(_FACTORS, repeat=2))
_CUBICS = (
    ("primary_cubic", np.asarray(_PRIMARY)),
    ("fallback_cubic", np.asarray([pair for pair in _FULL if pair not in _PRIMARY])),
)
_QUINTIC = np.asarray(_FULL)
_SEPTIC = np.asarray(
    [
        (factor, factor, a, b)
        for factor in (0.15, 0.3, 0.5)
        for a, b in product((-4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0), repeat=2)
    ]
)


def _smooth_controls(start, first, last, end, *interior):
    """Align the first and last three controls for zero endpoint curvature."""
    return np.stack(
        np.broadcast_arrays(
            start, start + first, start + 2 * first, *interior, end - 2 * last, end - last, end
        ),
        axis=-2,
    )


def _lane_boundaries(centerline, p0, p3, half_width, normals):
    """Pin end cross sections to the travel tangents rather than secant estimates."""
    offset = half_width * polyline.left_normals_batch(centerline)
    left, right = centerline + offset, centerline - offset
    for i, point, normal in ((0, p0, normals[0]), (-1, p3, normals[1])):
        delta = half_width * normal
        left[..., i, :], right[..., i, :] = point + delta, point - delta
    return left, right


def _polyline_curvatures(deltas: np.ndarray, segment_lengths: np.ndarray) -> np.ndarray:
    """Return unsigned discrete curvature without materializing headings."""
    first, second = deltas[..., :-1, :], deltas[..., 1:, :]
    cross = first[..., 0] * second[..., 1] - first[..., 1] * second[..., 0]
    dot = np.sum(first * second, axis=-1)
    turns = np.abs(np.arctan2(cross, dot))
    scale = np.maximum(0.5 * (segment_lengths[..., :-1] + segment_lengths[..., 1:]), 1e-6)
    return turns / scale


def _curvature_excess(points, min_radius):
    delta = np.diff(points, axis=-2)
    curvature = _polyline_curvatures(delta, np.linalg.norm(delta, axis=-1))
    return np.maximum(0.0, curvature.max(axis=-1, initial=0.0) - (1.05 / min_radius + 1e-3))


def connector_surface_errors(centerlines, normals, lane_width, min_radius, pavement):
    """Score pinned centerlines (B, N, 2) in metres before final lane validation."""
    valid = is_simple(linestrings(centerlines))
    left, right = _lane_boundaries(
        centerlines, centerlines[:, 0], centerlines[:, -1], lane_width / 2, normals
    )
    surfaces = polygons(np.concatenate((left, right[:, ::-1]), axis=1))
    valid &= is_valid(surfaces)
    # Curvature and coverage both contribute, even on a turn that is too tight.
    outside = np.zeros(len(centerlines))
    exposed = valid.copy()
    exposed[valid] = ~covers(pavement, surfaces[valid])
    outside[exposed] = area(difference(surfaces[exposed], pavement))
    return valid, _curvature_excess(centerlines, min_radius), outside


def search_connector_geometry(
    p0: np.ndarray,
    h0: float,
    p3: np.ndarray,
    h3: float,
    lane_width: float,
    min_radius: float,
    step_size: float,
    surface_check,
    surface_error=None,
    *,
    surface_check_with_polygon=None,
    surface_failure_reason=None,
    batch_surface_error=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Search ordered curve families and return a checked lane surface in metres.

    Continuous recovery accepts either a scalar cost for one (N, 2) centerline
    or a batch cost returning one score per (B, N, 2) candidate in input order.
    """
    if surface_error is not None:
        if batch_surface_error is not None:
            raise ValueError("Provide either surface_error or batch_surface_error.")

        def batch_surface_error(points):
            return list(map(surface_error, points))

    _record_construction_metric("connector_searches")
    chord = float(np.linalg.norm(p3 - p0))
    if chord < 1e-6:
        raise ValueError("intersection connector endpoints coincide")
    heading_change = abs(float(spatial.normalize_angle(h3 - h0)))
    maximum_curve_length = 2.0 * chord
    maximum_lateral_excursion = 0.75 * chord
    if heading_change >= np.deg2rad(120.0):
        # Chord-only compactness makes every close-endpoint hairpin
        # impossible: a minimum-radius forward turn needs a finite loop even
        # as its endpoint chord approaches zero. Keep a radius-scaled search
        # envelope; curvature and pavement remain the acceptance gates.
        maximum_curve_length += 2.0 * (min_radius + lane_width) * heading_change
        maximum_lateral_excursion = max(maximum_lateral_excursion, 2.0 * min_radius + lane_width)
    direction = (p3 - p0) / chord
    normals = spatial.left_normal(h0), spatial.left_normal(h3)
    rejected = {"centerline": 0, "curvature": 0, "polygon": 0}
    spacing = min(step_size, 0.05)

    def surface_fits(centerline, left, right, polygon):
        if surface_check_with_polygon is not None:
            return surface_check_with_polygon(centerline, left, right, polygon)
        return surface_check(centerline, left, right)

    def excursion(points):
        relative = points - p0
        return np.max(
            np.abs(direction[0] * relative[..., 1] - direction[1] * relative[..., 0]), axis=-1
        )

    def check_curve(points, length):
        if length > maximum_curve_length or excursion(points) > maximum_lateral_excursion:
            return None
        result = evaluate_connector_surface(
            points,
            p0,
            h0,
            p3,
            h3,
            lane_width,
            min_radius,
            copy_centerline=False,
            endpoint_normals=normals,
        )
        if (
            result.surface_valid
            and not result.curvature_excess
            and surface_fits(*result.geometry, result.polygon)
        ):
            return result.geometry

    def template(points, kind):
        _record_construction_metric(f"template_{kind}_attempts")
        points = polyline.remove_repeated_vertices(points)
        if len(points) < 2:
            return None
        points[0], points[-1] = p0, p3
        geometry = check_curve(points, np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
        if geometry is not None:
            _record_construction_metric(f"template_{kind}_accepted")
            _record_construction_metric("connectors_accepted")
        return geometry

    selected = template(fit_reference_line(p0, h0, p3, h3, spacing), "reference")
    if selected is not None:
        return selected
    try:
        selected = template(connect_fillet(p0, h0, p3, h3, spacing), "fillet")
    except ValueError:
        selected = None
    if selected is not None:
        return selected

    count = max(8, int(np.ceil(chord / step_size)) + 1)
    dense_count = max(8, int(np.ceil(chord / spacing)) + 1)
    curvature_limit = 1.05 / min_radius + 1e-3

    def fine_surface(controls):
        # Densify only viable curves. Check pavement before allocating boundary lines.
        center = Bezier.get_curve(controls, n_interpolation=dense_count)
        left, right = _lane_boundaries(center, p0, p3, lane_width / 2, normals)
        polygon = Polygon(np.vstack((left, right[::-1])))
        if polygon.is_valid and polygon.area > 1e-3:
            if surface_fits(center, left, right, polygon):
                _record_construction_metric("geos_checks", 3)
                if is_valid_lane_surface(
                    LineString(left), LineString(right), polygon, min_area=1e-3
                ):
                    _record_construction_metric("connectors_accepted")
                    return center, left, right
            else:
                _record_construction_metric("surface_rejections")
        rejected["polygon"] += 1

    def controls_for(parameters, start, end, length, t0, t3):
        # Lateral shifts let the seventh-order curve steer around a third throat.
        delta = end - start
        normal = np.array([-delta[1], delta[0]]) / length
        return _smooth_controls(
            start,
            parameters[..., :1] * length * t0 / 2,
            parameters[..., 1:2] * length * t3 / 2,
            end,
            start + delta / 3 + parameters[..., 2:3] * lane_width * normal,
            start + 2 * delta / 3 + parameters[..., 3:] * lane_width * normal,
        )

    def control_grids():
        # Grid controls use double positions and the input angles' trig precision.
        start, end = np.asarray(p0, dtype=float), np.asarray(p3, dtype=float)
        length = float(np.linalg.norm(end - start))
        t0 = np.array([np.cos(h0), np.sin(h0)])
        t3 = np.array([np.cos(h3), np.sin(h3)])
        for name, grid in _CUBICS:
            first = start + (length * grid[:, :1]) * t0
            last = end - (length * grid[:, 1:]) * t3
            yield name, np.stack(np.broadcast_arrays(start, first, last, end), axis=1)
        yield "quintic", _smooth_controls(
            start, (0.5 * length * _QUINTIC[:, :1]) * t0, (0.5 * length * _QUINTIC[:, 1:]) * t3, end
        )
        yield "septic", controls_for(_SEPTIC, start, end, length, t0, t3)

    for name, controls in control_grids():
        _record_construction_metric(f"{name}_attempts")
        _record_construction_metric("numeric_candidates", len(controls))
        curves = Bezier.get_curves(controls, n_interpolation=count)
        steps = np.diff(curves, axis=1)
        segments = np.linalg.norm(steps, axis=2)
        lengths = segments.sum(axis=1)
        lateral = excursion(curves)
        curvature = _polyline_curvatures(steps, segments)
        centerline_ok = (
            (lengths >= chord)
            & (lengths <= maximum_curve_length)
            & (lateral <= maximum_lateral_excursion)
        )
        curvature_ok = curvature.max(axis=1) <= curvature_limit
        rejected["centerline"] += int(np.count_nonzero(~centerline_ok))
        rejected["curvature"] += int(np.count_nonzero(centerline_ok & ~curvature_ok))
        survivors = np.flatnonzero(centerline_ok & curvature_ok)
        if not len(survivors):
            continue
        _record_construction_metric("geos_checks", len(survivors))
        simple = is_simple(linestrings(curves[survivors]))
        rejected["centerline"] += int(np.count_nonzero(~simple))
        survivors = survivors[simple]
        k = curvature[survivors]
        score = (
            lengths[survivors]
            + 10 * np.sum(k**2, axis=1)
            + np.abs(np.diff(k, axis=1)).sum(axis=1)
            + 0.15 * lateral[survivors]
        )
        for index in survivors[np.argsort(score, kind="stable")]:
            selected = fine_surface(controls[index])
            if selected is not None:
                _record_construction_metric(f"{name}_accepted")
                return selected

    # Try forward constant-radius maneuvers before the expensive recovery search.
    _record_construction_metric("dubins_attempts")
    for extra in (0.0, 0.5, 1.0, 2.0):
        paths = Dubins(min_radius + extra * lane_width).get_all_paths(p0, h0, p3, h3)
        for path in sorted((path for path in paths if path is not None), key=lambda x: x.length):
            path.sample(p0, h0, step_size=spacing)
            points = polyline.remove_repeated_vertices(path.curve)
            points[0], points[-1] = p0, p3
            try:
                selected = check_curve(points, LineString(points).length)
            except ValueError:
                continue
            if selected is not None:
                _record_construction_metric("dubins_accepted")
                return selected

    state = construction_cache()
    recovery = state is None or state["continuous_recovery"]
    if recovery:
        _record_construction_metric("straight_lead_attempts")
        start_tangent = spatial.heading_unit(h0)
        end_tangent = spatial.heading_unit(h3)
        # Narrow throats need a straight lead before the quintic transition.
        for a, b in product((0.0, 0.25, 0.5, 0.65, 0.8), repeat=2):
            if not 0.0 < a + b < 0.95:
                continue
            start = p0 + a * chord * start_tangent
            end = p3 - b * chord * end_tangent
            lead = np.linspace(p0, start, int(np.ceil(a * chord / spacing)) + 1)[:-1]
            tail = np.linspace(end, p3, int(np.ceil(b * chord / spacing)) + 1)[1:]
            span = float(np.linalg.norm(end - start))
            middle_count = max(8, int(np.ceil(span / spacing)) + 1)
            for factor in (0.25, 0.4, 0.6, 0.8):
                controls = _smooth_controls(
                    start, factor * span * start_tangent / 2, factor * span * end_tangent / 2, end
                )
                middle = Bezier.get_curve(controls, n_interpolation=middle_count)
                points = np.vstack((lead, middle, tail))
                selected = check_curve(points, LineString(points).length)
                if selected is not None:
                    _record_construction_metric("straight_lead_accepted")
                    return selected

    if batch_surface_error is not None and recovery:
        from scipy.optimize import differential_evolution

        # Use coarse affine samples only for the objective, then validate the
        # optimizer's proposal at the original and fine sample spacings.
        optimization_spacing = min(max(step_size, 0.25), 0.5)
        coarse_count = max(8, int(np.ceil(chord / optimization_spacing)) + 1)
        _record_construction_metric("continuous_optimizer_calls")
        pose = p0, p3, chord, start_tangent, end_tangent
        base_controls = controls_for(np.zeros(4), *pose)
        basis_controls = controls_for(np.eye(4), *pose) - base_controls
        base_points = Bezier.get_curve(base_controls, n_interpolation=coarse_count)
        basis_points = Bezier.get_curves(basis_controls, n_interpolation=coarse_count)
        objective_values = {}

        def objective(parameters):
            population = np.atleast_2d(parameters.T)
            if parameters.ndim == 2:
                _record_construction_metric("continuous_optimizer_batches")
                _record_construction_metric("continuous_optimizer_candidates", len(population))
            keys = list(map(tuple, population))
            missing = list(dict.fromkeys(key for key in keys if key not in objective_values))
            if missing:
                points = base_points + np.einsum("si,ijk->sjk", missing, basis_points)
                values = np.asarray(batch_surface_error(points))
                if values.shape != (len(missing),):
                    raise ValueError("Expected one surface error per candidate.")
                objective_values.update(zip(missing, values))
            values = np.asarray([objective_values[key] for key in keys])
            return values[0] if parameters.ndim == 1 else values

        def stop_when_feasible(parameters, _convergence):
            return objective(parameters) <= 1e-9

        lateral_bound = max(4.0, maximum_lateral_excursion / lane_width)
        solution = differential_evolution(
            objective,
            [
                (0.02, 1.0),
                (0.02, 1.0),
                (-lateral_bound, lateral_bound),
                (-lateral_bound, lateral_bound),
            ],
            seed=0,
            maxiter=32,
            popsize=8,
            tol=1e-4,
            callback=stop_when_feasible,
            polish=False,
            updating="deferred",
            vectorized=True,
        )
        controls = controls_for(solution.x, *pose)
        _record_construction_metric("numeric_candidates")
        points = Bezier.get_curve(controls, n_interpolation=count)
        _record_construction_metric("geos_checks")
        line = LineString(points)
        delta = np.diff(points, axis=0)
        if not line.is_simple or line.length < chord:
            rejected["centerline"] += 1
        elif _polyline_curvatures(delta, np.linalg.norm(delta, axis=1)).max() > curvature_limit:
            rejected["curvature"] += 1
        elif line.length > maximum_curve_length or excursion(points) > maximum_lateral_excursion:
            rejected["centerline"] += 1
        else:
            selected = fine_surface(controls)
            if selected is not None:
                _record_construction_metric("continuous_optimizer_accepted")
                return selected

    if batch_surface_error is not None and not recovery:
        _record_construction_metric("continuous_optimizer_deferred")
        reason = "deterministic_search_exhausted"
    else:
        reason = (
            surface_failure_reason() if surface_failure_reason is not None else "search_exhausted"
        )
    _record_construction_metric(f"connector_failure_{reason}")
    raise ValueError(
        f"no valid curvature-constrained connector: chord={chord:.2f}m "
        f"min_radius={min_radius:.2f}m h0={np.degrees(h0):.1f}deg "
        f"h3={np.degrees(h3):.1f}deg p0={p0.tolist()} p3={p3.tolist()} "
        f"reason={reason} rejected={rejected}"
    )


def evaluate_connector_surface(
    centerline: np.ndarray,
    p0: np.ndarray,
    h0: float,
    p3: np.ndarray,
    h3: float,
    lane_width: float,
    min_radius: float,
    *,
    validate_surface: bool = True,
    copy_centerline: bool = True,
    endpoint_normals: tuple[np.ndarray, np.ndarray] | None = None,
) -> ConnectorSurface:
    """Evaluate one connector while retaining reusable surface geometry."""
    centerline = np.asarray(centerline, dtype=float)
    if copy_centerline:
        centerline = centerline.copy()
    centerline[0] = p0
    centerline[-1] = p3
    line = LineString(centerline)
    # With endpoints pinned above, polygonal length cannot be shorter than
    # their Euclidean distance. Only simplicity remains an independent gate.
    if not line.is_simple:
        return ConnectorSurface(centerline, None, None, None, False, np.inf, False)

    curvature_excess = float(_curvature_excess(centerline, min_radius))

    if endpoint_normals is None:
        endpoint_normals = spatial.left_normal(h0), spatial.left_normal(h3)
    left, right = _lane_boundaries(centerline, p0, p3, lane_width / 2, endpoint_normals)
    if validate_surface:
        left_line, right_line, polygon = build_lane_surface(left, right)
        surface_valid = is_valid_lane_surface(left_line, right_line, polygon, min_area=1e-3)
    else:
        polygon = Polygon(np.vstack((left, right[::-1])))
        surface_valid = False
    return ConnectorSurface(centerline, left, right, polygon, True, curvature_excess, surface_valid)


def iter_connector_templates(p0, h0, p3, h3, step_size, lane_width, min_radius):
    """Yield valid fillet and Bezier surfaces in order, retaining curvature excess.

    Endpoint positions, sample spacing, lane width and radius use metres.
    Headings are travel tangents in radians. Skip impossible templates.
    """
    for construct in (connect_fillet, connect_bezier):
        try:
            points = construct(p0, h0, p3, h3, step_size)
        except ValueError:
            continue
        surface = evaluate_connector_surface(points, p0, h0, p3, h3, lane_width, min_radius)
        if surface.surface_valid:
            yield surface


def build_connector_surface(
    centerline: np.ndarray,
    p0: np.ndarray,
    h0: float,
    p3: np.ndarray,
    h3: float,
    lane_width: float,
    min_radius: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build and validate one connector surface from a bundle centerline."""
    evaluation = evaluate_connector_surface(centerline, p0, h0, p3, h3, lane_width, min_radius)
    if not evaluation.centerline_valid:
        raise ValueError("intersection bundle connector centerline is invalid")
    if evaluation.curvature_excess > 0.0:
        raise ValueError("intersection bundle connector exceeds curvature limit")
    if not evaluation.surface_valid:
        raise ValueError("intersection bundle connector surface is invalid")
    return evaluation.geometry


def surface_outside_area(surface: Polygon, pavement: Polygon) -> float:
    """Return uncovered surface area, avoiding overlay for enclosed surfaces."""
    if pavement.covers(surface):
        return 0.0
    return float(surface.difference(pavement).area)


def surface_fits_pavement(surface: Polygon, pavement: Polygon, centerline: np.ndarray) -> bool:
    """Check the 0.01 square metre outside-area limit with exact witnesses.

    A box covered by the candidate and disjoint from pavement certifies a
    lower bound on uncovered area. Sampling only chooses witnesses; it never
    certifies acceptance. Ambiguous cases use the complete polygon overlay.
    """
    if pavement.covers(surface):
        return True
    indices = np.linspace(0, len(centerline) - 1, min(9, len(centerline)), dtype=int)
    samples = np.asarray(centerline)[indices]
    outside = ~covers(pavement, geometry_points(samples))
    for x, y in samples[outside]:
        witness = box(x - 0.1, y - 0.1, x + 0.1, y + 0.1)
        if witness.area > 0.01 and pavement.disjoint(witness) and surface.covers(witness):
            _record_construction_metric("certified_pavement_rejections")
            return False
    return float(surface.difference(pavement).area) <= 0.01
