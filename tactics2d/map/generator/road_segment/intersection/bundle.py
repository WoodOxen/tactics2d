# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Build intersection connector lane bundles."""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np
from shapely import covers, get_coordinates, prepare
from shapely.errors import GEOSException
from shapely.geometry import Polygon, box

from tactics2d.geometry import polyline, spatial

from ..lane_geometry import lane_polygons
from .connector import search_connector_geometry
from .connector_validation import (
    MAX_OUTSIDE_AREA_M2,
    MIN_SURFACE_AREA_M2,
    connector_surface_errors,
    evaluate_connector_surface,
    is_valid_connector_surface,
    surface_fits_pavement,
)
from .construction_cache import construction_cache


def _quintic_blend(progress):
    """Blend lane offsets with zero first and second derivatives at both ends."""
    return progress**3 * (10.0 - 15.0 * progress + 6.0 * progress**2)


def _bundle_transition(
    reference: np.ndarray, start_normal: np.ndarray, end_normal: np.ndarray
) -> np.ndarray:
    """Keep lane-count transitions inside the curved part of a movement."""
    count, samples = reference.shape[:2]
    lengths = np.linalg.norm(np.diff(reference, axis=1), axis=2)
    distances = np.column_stack((np.zeros(count), np.cumsum(lengths, axis=1)))
    starts = np.abs((reference - reference[:, :1]) @ start_normal) > 1e-5
    ends = np.abs((reference - reference[:, -1:]) @ end_normal) > 1e-5
    # All-false argmax returns zero, preserving the full straight interval.
    rows = np.arange(count)
    first = distances[rows, np.maximum(0, starts.argmax(axis=1) - 1), None]
    last = distances[rows, np.minimum(samples - 1, samples - ends[:, ::-1].argmax(axis=1)), None]
    progress = np.clip((distances - first) / np.maximum(last - first, 1e-9), 0, 1)
    return _quintic_blend(progress)


def _copy_bundle_result(result):
    """Copy mutable bundle arrays and metadata without recursive traversal."""
    geometries, metadata = result
    return (
        {
            pair: tuple(points.copy() for points in geometry)
            for pair, geometry in geometries.items()
        },
        {pair: dict(values) for pair, values in metadata.items()},
    )


def connector_bundle_geometries(
    pairs: list[tuple[int, int]],
    incoming_points: list[np.ndarray],
    outgoing_points: list[np.ndarray],
    h0: float,
    h3: float,
    lane_width: float,
    min_radius: float,
    step_size: float,
    *,
    pavement,
) -> tuple[
    dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]],
    dict[tuple[int, int], dict[str, float | str]],
]:
    """Build one shared movement curve and offset all connector lanes from it."""
    args = pairs, incoming_points, outgoing_points, h0, h3, lane_width, min_radius, step_size
    state = construction_cache()
    if state is None:
        return _construct_bundle(*args, pavement=pavement)
    key = (
        tuple(pairs),
        np.asarray(incoming_points, dtype=float).tobytes(),
        np.asarray(outgoing_points, dtype=float).tobytes(),
        h0,
        h3,
        lane_width,
        min_radius,
        step_size,
        state["continuous_recovery"],
    )
    cache, exact = state["bundles"], state["exact_bundles"]
    request = key, hash(pavement)
    known = exact.get(request)
    if known is not None and known[0].equals_exact(pavement, 0.0):
        exact.move_to_end(request)
        _, result, error = known
        if error is not None:
            raise ValueError(error)
        return _copy_bundle_result(result)

    def remember(result, error=None):
        exact[request] = pavement, result, error
        exact.move_to_end(request)
        if len(exact) > 256:
            exact.popitem(last=False)

    if key in cache:
        previous, result, footprints = cache[key]
        if previous.equals_exact(pavement, 0.0) or all(
            surface_fits_pavement(shape, pavement, center) for shape, center in footprints
        ):
            cache.move_to_end(key)
            remember(result)
            return _copy_bundle_result(result)
    try:
        result = _construct_bundle(*args, pavement=pavement)
    except ValueError as error:
        remember(None, str(error))
        cache.pop(key, None)
        raise
    saved = _copy_bundle_result(result)
    footprints = tuple(
        (lane_polygons(left, right), center) for center, left, right in saved[0].values()
    )
    remember(saved)
    cache[key] = pavement, saved, footprints
    cache.move_to_end(key)
    if len(cache) > 128:
        cache.popitem(last=False)
    return result


def _failure_domain(pavement, surfaces, start, end):
    """Find a common uncovered hole or bound every tested lane in the chord frame."""
    if not surfaces:
        return None, None
    if pavement.geom_type == "Polygon":
        for ring in pavement.interiors:
            gap = Polygon(ring).buffer(-1e-6)
            if (
                gap.area > MAX_OUTSIDE_AREA_M2
                and surfaces[0].covers(gap)
                and np.all(covers(surfaces, gap))
            ):
                return None, gap
    dx, dy = end - start
    heading = np.arctan2(dy, dx)
    basis = np.column_stack((spatial.heading_unit(heading), spatial.left_normal(heading)))
    x, y = ((get_coordinates(surfaces) - start) @ basis).T
    bounds = box(x.min() - 1e-6, y.min() - 1e-6, x.max() + 1e-6, y.max() + 1e-6)
    return pavement, Polygon(get_coordinates(bounds) @ basis.T + start)


@contextmanager
def _coverage(pavement, starts, h0, ends, h3, width, radius, step, pairs=()):
    """Reuse a failed search only when changed pavement cannot alter a decision."""
    state = construction_cache()
    # Continuous lane-bundle objectives use additional surface queries.
    if state is None or (pairs and state["continuous_recovery"]):
        yield lambda shape, center: surface_fits_pavement(shape, pavement, center)
        return
    failures = state.setdefault("connector_failures", {})
    key = (
        tuple(pairs),
        starts.dtype,
        starts.tobytes(),
        h0,
        ends.dtype,
        ends.tobytes(),
        h3,
        width,
        radius,
        step,
        state["continuous_recovery"],
    )
    if key in failures:
        previous, domain, message = failures[key]
        try:
            changed = (
                pavement if previous is None else state["pavement_changes"](pavement, previous)
            )
            if domain is None or (pavement.is_valid and changed.disjoint(domain)):
                raise ValueError(message)
        except GEOSException:
            pass

    tested = []

    def fits(shape, center):
        tested.append(shape)
        return surface_fits_pavement(shape, pavement, center)

    try:
        yield fits
    except ValueError as error:
        if not tested or pavement.is_valid:
            try:
                a, b = np.atleast_2d(starts)[0], np.atleast_2d(ends)[0]
                previous, domain = _failure_domain(pavement, tested, a, b)
            except GEOSException:
                raise error
            if key not in failures and len(failures) >= 256:
                failures.pop(next(iter(failures)))
            failures[key] = previous, domain, str(error)
        raise


def _single_connector(start, h0, end, h3, lane_width, radius, step, pavement):
    pose = start, h0, end, h3, lane_width, radius, step
    with _coverage(pavement, *pose) as fits:
        return search_connector_geometry(
            *pose,
            surface_check=None,
            surface_check_with_polygon=lambda center, left, right, shape: fits(shape, center),
        )


def _construct_bundle(
    pairs, incoming_points, outgoing_points, h0, h3, lane_width, min_radius, step_size, *, pavement
):
    prepare(pavement)
    if len(pairs) == 1:
        inc_lane_idx, out_lane_idx = pairs[0]

        geometry = _single_connector(
            incoming_points[inc_lane_idx],
            h0,
            outgoing_points[out_lane_idx],
            h3,
            lane_width,
            min_radius,
            step_size,
            pavement,
        )
        return {pairs[0]: geometry}, {
            pairs[0]: {
                "bundle_mode": "single",
                "bundle_start_offset_m": 0.0,
                "bundle_end_offset_m": 0.0,
            }
        }

    starts = np.asarray([incoming_points[inc_idx] for inc_idx, _ in pairs], dtype=float)
    ends = np.asarray([outgoing_points[out_idx] for _, out_idx in pairs], dtype=float)
    reference_start = np.mean(starts, axis=0)
    reference_end = np.mean(ends, axis=0)
    start_normal = spatial.left_normal(h0)
    end_normal = spatial.left_normal(h3)
    start_offsets = (starts - reference_start) @ start_normal
    end_offsets = (ends - reference_end) @ end_normal

    # A close hairpin and a lane split are different geometric operations.
    # Offsetting an RLR loop while its lane count changes can fold the inside
    # lane even though both operations are feasible in sequence. Complete the
    # direction change with one lane, then split on the outgoing tangent.
    split_bundle = len({incoming for incoming, _ in pairs}) == 1
    merge_bundle = len({outgoing for _, outgoing in pairs}) == 1
    heading_change = abs(float(spatial.normalize_angle(h3 - h0)))
    if merge_bundle and not split_bundle and heading_change >= np.deg2rad(120.0):
        reversed_pairs = [(outgoing, incoming) for incoming, outgoing in pairs]
        reversed_geometries, reversed_metadata = connector_bundle_geometries(
            reversed_pairs,
            outgoing_points,
            incoming_points,
            h3 + np.pi,
            h0 + np.pi,
            lane_width,
            min_radius,
            step_size,
            pavement=pavement,
        )
        geometries = {}
        metadata = {}
        for pair, reversed_pair in zip(pairs, reversed_pairs):
            centerline, left, right = reversed_geometries[reversed_pair]
            geometries[pair] = centerline[::-1], right[::-1], left[::-1]
            values = reversed_metadata[reversed_pair]
            metadata[pair] = {
                "bundle_mode": "segmented_merge",
                "bundle_start_offset_m": values["bundle_end_offset_m"],
                "bundle_end_offset_m": values["bundle_start_offset_m"],
            }
        return geometries, metadata
    if split_bundle and heading_change >= np.deg2rad(120.0):
        maximum_offset = max(abs(float(offset)) for offset in end_offsets)
        base_transition = max(2.0 * lane_width, float(np.sqrt(6.0 * maximum_offset * min_radius)))
        tangent = spatial.heading_unit(h3)
        for factor in (1.0, 1.25, 1.5, 2.0, 2.5, 3.0):
            transition_length = factor * base_transition
            branch = reference_end - transition_length * tangent

            try:
                trunk, _, _ = _single_connector(
                    reference_start, h0, branch, h3, lane_width, min_radius, step_size, pavement
                )
            except ValueError:
                continue
            count = max(8, int(np.ceil(transition_length / min(step_size, 0.05))) + 1)
            progress = np.linspace(0.0, 1.0, count)
            smooth = _quintic_blend(progress)
            base = branch + np.outer(progress * transition_length, tangent)
            geometries = {}
            for pair, end, offset in zip(pairs, ends, end_offsets):
                offset = float(offset)
                tail = base + smooth[:, None] * offset * end_normal
                centerline = np.vstack((trunk[:-1], tail))
                evaluation = evaluate_connector_surface(
                    centerline, starts[0], h0, end, h3, lane_width, min_radius
                )
                if not (
                    evaluation.centerline_valid
                    and evaluation.curvature_excess <= 0.0
                    and evaluation.surface_valid
                    and surface_fits_pavement(evaluation.polygon, pavement, centerline)
                ):
                    break
                geometries[pair] = evaluation.geometry
            if len(geometries) == len(pairs):
                return geometries, {
                    pair: {
                        "bundle_mode": "segmented_split",
                        "bundle_start_offset_m": 0.0,
                        "bundle_end_offset_m": float(offset),
                    }
                    for pair, offset in zip(pairs, end_offsets)
                }

    endpoint_normals = start_normal, end_normal
    constant_offsets = np.array_equal(start_offsets, end_offsets)

    def lane_centerlines(reference):
        normals = polyline.left_normals_batch(reference)
        normals[:, 0], normals[:, -1] = endpoint_normals
        # Only exactly equal offsets can skip the transition without moving a lane.
        smooth = (
            None if constant_offsets else _bundle_transition(reference, start_normal, end_normal)
        )
        for pair, start, end, offset0, offset1 in zip(
            pairs, starts, ends, start_offsets, end_offsets
        ):
            offset = (
                offset0 if smooth is None else (offset0 + smooth * (offset1 - offset0))[..., None]
            )
            points = reference + offset * normals
            points[:, 0], points[:, -1] = start, end
            yield pair, points

    curvature_feasible = pavement_feasible = False

    def bundle_surface_errors(reference):
        nonlocal curvature_feasible, pavement_feasible
        valid = np.ones(len(reference), dtype=bool)
        curvature_error = np.zeros(len(reference))
        pavement_error = np.zeros(len(reference))
        for _, points in lane_centerlines(reference):
            accepted, excess, outside = connector_surface_errors(
                points[valid], endpoint_normals, lane_width, min_radius, pavement
            )
            curvature_error[valid] += 1000 * excess
            pavement_error[valid] += np.maximum(0.0, outside - MAX_OUTSIDE_AREA_M2)
            valid[valid] = accepted
            if not valid.any():
                break
        curvature_feasible |= (valid & (curvature_error <= 0.0)).any()
        pavement_feasible |= (valid & (pavement_error <= 0.0)).any()
        return np.where(valid, curvature_error + pavement_error, 1e6)

    def optimizer_failure_reason():
        return {
            (True, False): "pavement_limited",
            (False, True): "geometry_limited",
            (False, False): "coupled_constraints",
            (True, True): "search_exhausted",
        }[curvature_feasible, pavement_feasible]

    geometries = {}

    def bundle_fits_pavement(reference, _left, _right):
        geometries.clear()
        for pair, points in lane_centerlines(reference[None]):
            center = points[0]
            lane = evaluate_connector_surface(
                center,
                center[0],
                h0,
                center[-1],
                h3,
                lane_width,
                min_radius,
                validate_surface=False,
                copy_centerline=False,
                endpoint_normals=endpoint_normals,
            )
            if not (
                lane.centerline_valid
                and lane.curvature_excess <= 0.0
                and lane.polygon.is_valid
                and lane.polygon.area > MIN_SURFACE_AREA_M2
                and fits(lane.polygon, lane.centerline)
                and is_valid_connector_surface(lane.left, lane.right, lane.polygon)
            ):
                return False
            geometries[pair] = lane.geometry
        return True

    # Every successful search ends with the accepted bundle in geometries.
    with _coverage(
        pavement, starts, h0, ends, h3, lane_width, min_radius, step_size, pairs
    ) as fits:
        search_connector_geometry(
            reference_start,
            h0,
            reference_end,
            h3,
            lane_width,
            min_radius,
            step_size,
            surface_check=bundle_fits_pavement,
            batch_surface_error=bundle_surface_errors,
            surface_failure_reason=optimizer_failure_reason,
        )
    parallel = (
        len({inc for inc, _ in pairs}) == len(pairs)
        and len({out for _, out in pairs}) == len(pairs)
        and np.all(np.abs(start_offsets - end_offsets) <= 2e-3)
    )
    mode = "parallel" if parallel else "transition"
    return geometries, {
        pair: {
            "bundle_mode": mode,
            "bundle_start_offset_m": float(start_offset),
            "bundle_end_offset_m": float(end_offset),
        }
        for pair, start_offset, end_offset in zip(pairs, start_offsets, end_offsets)
    }
