# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Search ordered families of intersection connector curves."""

from __future__ import annotations

from itertools import product

import numpy as np
from shapely import is_simple, linestrings
from shapely.geometry import LineString

from tactics2d.geometry import polyline, spatial
from tactics2d.interpolator import Bezier, Dubins

from ..lane_geometry import lane_polygons, pinned_lane_boundaries
from ..reference_curve import connect_bezier, connect_fillet, fit_reference_line
from . import connector_validation, construction_metrics
from .construction_cache import construction_cache

# Preserve the original connector imports for map builders and diagnostics.
ConnectorSurface = connector_validation.ConnectorSurface
build_connector_surface = connector_validation.build_connector_surface
connector_surface_errors = connector_validation.connector_surface_errors
evaluate_connector_surface = connector_validation.evaluate_connector_surface
surface_fits_pavement = connector_validation.surface_fits_pavement
surface_outside_area = connector_validation.surface_outside_area
collect_construction_metrics = construction_metrics.collect_construction_metrics
record_construction_metric = construction_metrics.record_construction_metric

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


def _septic_controls(parameters, start, end, length, t0, t3, lane_width):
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


def _control_grids(p0, h0, p3, h3, lane_width):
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
    yield "septic", _septic_controls(_SEPTIC, start, end, length, t0, t3, lane_width)


def _optimize_controls(
    p0,
    p3,
    chord,
    start_tangent,
    end_tangent,
    lane_width,
    step_size,
    maximum_lateral_excursion,
    batch_surface_error,
):
    """Fit a seventh-order curve using the caller's batch cost and a fixed search budget."""
    from scipy.optimize import differential_evolution

    # Use coarse affine samples only for the objective, then validate the
    # optimizer's proposal at the original and fine sample spacings.
    optimization_spacing = min(max(step_size, 0.25), 0.5)
    coarse_count = max(8, int(np.ceil(chord / optimization_spacing)) + 1)
    record_construction_metric("continuous_optimizer_calls")
    pose = p0, p3, chord, start_tangent, end_tangent, lane_width
    base_controls = _septic_controls(np.zeros(4), *pose)
    basis_controls = _septic_controls(np.eye(4), *pose) - base_controls
    base_points = Bezier.get_curve(base_controls, n_interpolation=coarse_count)
    basis_points = Bezier.get_curves(basis_controls, n_interpolation=coarse_count)
    objective_values = {}

    def objective(parameters):
        population = np.atleast_2d(parameters.T)
        if parameters.ndim == 2:
            record_construction_metric("continuous_optimizer_batches")
            record_construction_metric("continuous_optimizer_candidates", len(population))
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
    return _septic_controls(solution.x, *pose)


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

    record_construction_metric("connector_searches")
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
        record_construction_metric(f"template_{kind}_attempts")
        points = polyline.remove_repeated_vertices(points)
        if len(points) < 2:
            return None
        points[0], points[-1] = p0, p3
        geometry = check_curve(points, polyline.arc_length(points))
        if geometry is not None:
            record_construction_metric(f"template_{kind}_accepted")
            record_construction_metric("connectors_accepted")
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
    limit = connector_validation.curvature_limit(min_radius)

    def fine_surface(controls):
        # Densify only viable curves. Check pavement before allocating boundary lines.
        center = Bezier.get_curve(controls, n_interpolation=dense_count)
        left, right = pinned_lane_boundaries(center, p0, p3, lane_width / 2, normals)
        polygon = lane_polygons(left, right)
        if polygon.is_valid and polygon.area > connector_validation.MIN_SURFACE_AREA_M2:
            if surface_fits(center, left, right, polygon):
                record_construction_metric("geos_checks", 3)
                if connector_validation.is_valid_connector_surface(left, right, polygon):
                    record_construction_metric("connectors_accepted")
                    return center, left, right
            else:
                record_construction_metric("surface_rejections")
        rejected["polygon"] += 1

    for name, controls in _control_grids(p0, h0, p3, h3, lane_width):
        record_construction_metric(f"{name}_attempts")
        record_construction_metric("numeric_candidates", len(controls))
        curves = Bezier.get_curves(controls, n_interpolation=count)
        segments, curvature = polyline.segment_lengths_and_abs_curvatures(
            curves, min_spacing=connector_validation.MIN_CURVATURE_SPACING_M
        )
        lengths = segments.sum(axis=1)
        lateral = excursion(curves)
        centerline_ok = (
            (lengths >= chord)
            & (lengths <= maximum_curve_length)
            & (lateral <= maximum_lateral_excursion)
        )
        curvature_ok = curvature.max(axis=1) <= limit
        rejected["centerline"] += int(np.count_nonzero(~centerline_ok))
        rejected["curvature"] += int(np.count_nonzero(centerline_ok & ~curvature_ok))
        survivors = np.flatnonzero(centerline_ok & curvature_ok)
        if not len(survivors):
            continue
        record_construction_metric("geos_checks", len(survivors))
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
                record_construction_metric(f"{name}_accepted")
                return selected

    # Try forward constant-radius maneuvers before the expensive recovery search.
    record_construction_metric("dubins_attempts")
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
                record_construction_metric("dubins_accepted")
                return selected

    state = construction_cache()
    recovery = state is None or state["continuous_recovery"]
    if recovery:
        record_construction_metric("straight_lead_attempts")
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
                    record_construction_metric("straight_lead_accepted")
                    return selected

    if batch_surface_error is not None and recovery:
        controls = _optimize_controls(
            p0,
            p3,
            chord,
            start_tangent,
            end_tangent,
            lane_width,
            step_size,
            maximum_lateral_excursion,
            batch_surface_error,
        )
        record_construction_metric("numeric_candidates")
        points = Bezier.get_curve(controls, n_interpolation=count)
        record_construction_metric("geos_checks")
        line = LineString(points)
        if not line.is_simple or line.length < chord:
            rejected["centerline"] += 1
        elif (
            polyline.segment_lengths_and_abs_curvatures(
                points, min_spacing=connector_validation.MIN_CURVATURE_SPACING_M
            )[1].max()
            > limit
        ):
            rejected["curvature"] += 1
        elif line.length > maximum_curve_length or excursion(points) > maximum_lateral_excursion:
            rejected["centerline"] += 1
        else:
            selected = fine_surface(controls)
            if selected is not None:
                record_construction_metric("continuous_optimizer_accepted")
                return selected

    if batch_surface_error is not None and not recovery:
        record_construction_metric("continuous_optimizer_deferred")
        reason = "deterministic_search_exhausted"
    else:
        reason = (
            surface_failure_reason() if surface_failure_reason is not None else "search_exhausted"
        )
    record_construction_metric(f"connector_failure_{reason}")
    raise ValueError(
        f"no valid curvature-constrained connector: chord={chord:.2f}m "
        f"min_radius={min_radius:.2f}m h0={np.degrees(h0):.1f}deg "
        f"h3={np.degrees(h3):.1f}deg p0={p0.tolist()} p3={p3.tolist()} "
        f"reason={reason} rejected={rejected}"
    )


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
