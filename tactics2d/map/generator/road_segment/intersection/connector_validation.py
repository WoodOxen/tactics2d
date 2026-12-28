# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Check intersection connector curvature and pavement coverage."""

from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple

import numpy as np
from shapely import area, covers, difference, intersects_xy, is_simple, is_valid, linestrings
from shapely.geometry import LineString, Polygon, box

from tactics2d.geometry import polyline, spatial

from ..lane_geometry import lane_polygons, pinned_lane_boundaries
from ..lane_selection import is_valid_lane_surface
from .construction_metrics import record_construction_metric

MAX_OUTSIDE_AREA_M2 = 0.01
MIN_SURFACE_AREA_M2 = 1e-3
MIN_CURVATURE_SPACING_M = 1e-6


class ConnectorSurface(NamedTuple):
    """Hold one evaluated connector and its reusable surface."""

    # Pickle uses the established public path so older releases can read new surfaces.
    __module__ = f"{__package__}.connector"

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


def curvature_limit(min_radius: float) -> float:
    """Return the allowed inverse radius in rad/m, including discretization tolerance."""
    return 1.05 / min_radius + 1e-3


def _curvature_excess(points, min_radius):
    _, curvature = polyline.segment_lengths_and_abs_curvatures(
        points, min_spacing=MIN_CURVATURE_SPACING_M
    )
    return np.maximum(0.0, curvature.max(axis=-1, initial=0.0) - curvature_limit(min_radius))


def connector_surface_errors(centerlines, normals, lane_width, min_radius, pavement):
    """Score pinned centerlines (B, N, 2) in metres before final lane validation."""
    valid = is_simple(linestrings(centerlines))
    left, right = pinned_lane_boundaries(
        centerlines, centerlines[:, 0], centerlines[:, -1], lane_width / 2, normals
    )
    surfaces = lane_polygons(left, right)
    valid &= is_valid(surfaces)
    # Curvature and coverage both contribute, even on a turn that is too tight.
    outside = np.zeros(len(centerlines))
    exposed = valid.copy()
    exposed[valid] = ~covers(pavement, surfaces[valid])
    outside[exposed] = area(difference(surfaces[exposed], pavement))
    return valid, _curvature_excess(centerlines, min_radius), outside


def is_valid_connector_surface(left, right, polygon) -> bool:
    """Validate both boundaries and their precomputed polygon at the connector area limit."""
    return is_valid_lane_surface(
        LineString(left), LineString(right), polygon, min_area=MIN_SURFACE_AREA_M2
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
    left, right = pinned_lane_boundaries(centerline, p0, p3, lane_width / 2, endpoint_normals)
    polygon = lane_polygons(left, right)
    surface_valid = validate_surface and is_valid_connector_surface(left, right, polygon)
    return ConnectorSurface(centerline, left, right, polygon, True, curvature_excess, surface_valid)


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


@lru_cache(maxsize=256)
def _witness_indices(count):
    """Reuse the same nine or fewer sample stations on equally sized curves."""
    return np.linspace(0, count - 1, min(9, count), dtype=int)


def surface_fits_pavement(surface: Polygon, pavement: Polygon, centerline: np.ndarray) -> bool:
    """Check the 0.01 square metre outside-area limit with exact witnesses.

    A box covered by the candidate and disjoint from pavement certifies a
    lower bound on uncovered area. Sampling only chooses witnesses; it never
    certifies acceptance. Ambiguous cases use the complete polygon overlay.
    """
    if pavement.covers(surface):
        return True
    samples = np.asarray(centerline)[_witness_indices(len(centerline))]
    # A point on a pavement boundary counts as covered.
    outside = ~intersects_xy(pavement, samples[:, 0], samples[:, 1])
    for x, y in samples[outside]:
        witness = box(x - 0.1, y - 0.1, x + 0.1, y + 0.1)
        if (
            witness.area > MAX_OUTSIDE_AREA_M2
            and pavement.disjoint(witness)
            and surface.covers(witness)
        ):
            record_construction_metric("certified_pavement_rejections")
            return False
    return float(surface.difference(pavement).area) <= MAX_OUTSIDE_AREA_M2
