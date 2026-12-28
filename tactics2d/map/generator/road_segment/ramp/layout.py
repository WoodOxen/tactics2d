# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Plan ramp taper and auxiliary-lane geometry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from tactics2d.geometry import polyline, spatial

from ..reference_curve import connect_bezier

RampKind = Literal["exit", "entrance"]
MainRoadType = Literal["freeway", "urban"]
RampSide = Literal["right", "left"]


def _align_heading_to_chord(
    start_point: np.ndarray, end_point: np.ndarray, heading: float
) -> float:
    """Repair a ramp endpoint heading that is inconsistent with the chord direction.

    When the angular deviation between ``heading`` and the chord exceeds
    ``max_error``, the chord heading is substituted to prevent extreme Bezier
    curves in the connector lane.

    Args:
        start_point: Connector start point ``(x, y)``.
        end_point: Connector end point ``(x, y)``.
        heading: Original heading in radians.
    Returns:
        Corrected heading in radians.
    """
    start_point = spatial.as_point(start_point)
    end_point = spatial.as_point(end_point)
    chord = end_point - start_point

    if np.linalg.norm(chord) < 1e-6:
        return float(heading)

    chord_heading = float(np.arctan2(chord[1], chord[0]))
    if abs(spatial.normalize_angle(float(heading) - chord_heading)) > np.pi / 3.0:
        return chord_heading

    return float(heading)


def plan_ramp_intervals(
    kind: RampKind,
    ramp_s: float,
    boundary_length: float,
    taper_length: float,
    parallel_length: float,
) -> tuple[float, float, float, float, tuple[float, float]]:
    """Compute longitudinal s-intervals for the ramp auxiliary lane on the main boundary.

    Args:
        kind: ``"exit"`` or ``"entrance"``.
        ramp_s: Arc-length of the ramp attachment point on the boundary polyline.
        boundary_length: Total arc-length of the boundary polyline in metres.
        taper_length: Taper zone length in metres.
        parallel_length: Parallel zone length in metres.

    Returns:
        Tuple ``(parallel_s_start, parallel_s_end, taper_s_start, taper_s_end,
        edge_gap)`` where ``edge_gap`` is the ``(start, end)`` gap interval
        passed to the segmented boundary builder.
    """
    if kind == "exit":
        parallel_s_end = float(np.clip(ramp_s, taper_length + parallel_length, boundary_length))
        parallel_s_start = parallel_s_end - parallel_length
        taper_s_start = parallel_s_start - taper_length
        taper_s_end = parallel_s_start
        edge_gap = (taper_s_start, parallel_s_end)
    else:
        parallel_s_start = float(
            np.clip(ramp_s, 0.0, boundary_length - parallel_length - taper_length)
        )
        parallel_s_end = parallel_s_start + parallel_length
        taper_s_start = parallel_s_end
        taper_s_end = taper_s_start + taper_length
        edge_gap = (parallel_s_start, taper_s_end)

    return parallel_s_start, parallel_s_end, taper_s_start, taper_s_end, edge_gap


@dataclass
class _AuxLaneGeometry:
    """Auxiliary lane and connector geometry for one ramp kind.

    Attributes:
        aux_inner: Inner (main-road-side) boundary polyline of the auxiliary lane.
        aux_outer: Outer (ramp-side) boundary polyline of the auxiliary lane.
        connector_start: Start point of the connector lane centerline.
        connector_start_heading: Heading at ``connector_start`` in radians.
        connector_end: End point of the connector lane centerline.
        connector_end_heading: Heading at ``connector_end`` in radians.
        aux_tag: Custom-tag segment label for auxiliary lane elements.
        connector_tag: Custom-tag segment label for connector lane elements.
    """

    aux_inner: np.ndarray
    aux_outer: np.ndarray
    connector_start: np.ndarray
    connector_start_heading: float
    connector_end: np.ndarray
    connector_end_heading: float
    aux_tag: str
    connector_tag: str


def build_aux_lane_geometry(
    kind: RampKind,
    attach_boundary: np.ndarray,
    taper_s_start: float,
    taper_s_end: float,
    parallel_s_start: float,
    parallel_s_end: float,
    step_size: float,
    lane_w: float,
    ramp_side: RampSide,
    ramp_point: np.ndarray,
    ramp_heading: float,
) -> _AuxLaneGeometry:
    """Compute ramp auxiliary lane and connector geometry.

    For exit ramps the taper precedes the parallel zone (upstream); for
    entrance ramps the parallel zone precedes the taper (downstream).  The
    connector bridges the parallel-zone tip to the ramp socket.

    Args:
        kind: ``"exit"`` or ``"entrance"``.
        attach_boundary: Main-road edge boundary polyline on the ramp side.
        taper_s_start: Arc-length start of the taper zone.
        taper_s_end: Arc-length end of the taper zone.
        parallel_s_start: Arc-length start of the parallel zone.
        parallel_s_end: Arc-length end of the parallel zone.
        step_size: Bezier sampling interval in metres.
        lane_w: Lane width in metres.
        ramp_side: Side of the main road where the ramp attaches.
        ramp_point: Ramp endpoint in world coordinates.
        ramp_heading: Ramp travel heading in radians.

    Returns:
        Auxiliary-lane geometry for the configured ramp kind.
    """
    n_taper = max(8, int((taper_s_end - taper_s_start) / step_size) + 1)
    taper_pos, taper_hdgs, _ = polyline.sample_uniformly(
        attach_boundary, taper_s_start, taper_s_end, n_taper
    )

    n_parallel = max(4, int((parallel_s_end - parallel_s_start) / step_size) + 1)
    parallel_pos, parallel_hdgs, parallel_right_normals = polyline.sample_uniformly(
        attach_boundary, parallel_s_start, parallel_s_end, n_parallel
    )

    out_normals = parallel_right_normals if ramp_side == "right" else -parallel_right_normals
    parallel_outer = parallel_pos + lane_w * out_normals

    if kind == "exit":
        taper_outer = connect_bezier(
            taper_pos[0],
            float(taper_hdgs[0]),
            parallel_outer[0],
            float(parallel_hdgs[0]),
            step_size,
        )
        connector_start = parallel_pos[-1] + 0.5 * lane_w * out_normals[-1]
        connector_end = spatial.as_point(ramp_point)
        connector_end_heading = _align_heading_to_chord(
            connector_start, connector_end, float(ramp_heading)
        )
        return _AuxLaneGeometry(
            aux_inner=np.vstack([taper_pos, parallel_pos[1:]]),
            aux_outer=np.vstack([taper_outer, parallel_outer[1:]]),
            connector_start=connector_start,
            connector_start_heading=float(parallel_hdgs[-1]),
            connector_end=connector_end,
            connector_end_heading=connector_end_heading,
            aux_tag="exit_auxiliary_taper_parallel",
            connector_tag="exit_connector",
        )

    taper_outer = connect_bezier(
        parallel_outer[-1],
        float(parallel_hdgs[-1]),
        taper_pos[-1],
        float(taper_hdgs[-1]),
        step_size,
    )
    connector_end = parallel_pos[0] + 0.5 * lane_w * out_normals[0]
    connector_start = spatial.as_point(ramp_point)
    connector_start_heading = _align_heading_to_chord(
        connector_start, connector_end, float(ramp_heading)
    )
    return _AuxLaneGeometry(
        aux_inner=np.vstack([parallel_pos, taper_pos[1:]]),
        aux_outer=np.vstack([parallel_outer, taper_outer[1:]]),
        connector_start=connector_start,
        connector_start_heading=connector_start_heading,
        connector_end=connector_end,
        connector_end_heading=float(parallel_hdgs[0]),
        aux_tag="entrance_parallel_taper",
        connector_tag="entrance_connector",
    )
