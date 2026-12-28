# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Socket-driven entrance and exit ramp generators."""

from __future__ import annotations

import numpy as np
from shapely.geometry import Polygon

from tactics2d.geometry import polyline, spatial
from tactics2d.map import DraftMap
from tactics2d.map.element import Area, LaneRelationship
from tactics2d.map.generator.rules.lane_marking_rules import (
    get_roadline_render_kwargs,
    ramp_marking_token,
)

from ..elements import build_lane_from_boundaries, build_roadline_from_points, link_lanes
from ..interface import build_lane_interface
from ..lane_geometry import centerline_from_boundaries
from ..reference_curve import connect_bezier, fit_reference_line
from .layout import MainRoadType, RampKind, RampSide, build_aux_lane_geometry, plan_ramp_intervals
from .main_road import build_freeway_main_road, build_single_lane_from_center, build_urban_main_road


def _build_ramp(
    *,
    kind: RampKind,
    main_road_type: MainRoadType,
    ramp_side: RampSide,
    main_start_point: np.ndarray,
    main_start_heading: float,
    main_end_point: np.ndarray,
    main_end_heading: float,
    ramp_point: np.ndarray,
    ramp_heading: float,
    main_lane_count: int,
    backward_lane_count: int,
    lane_width: float,
    main_speed_limit: float,
    ramp_speed_limit: float,
    taper_length: float,
    parallel_length: float,
    step_size: float,
) -> DraftMap:
    """Shared core builder for exit and entrance ramp generators.

    Geometry overview
    -----------------
    A ramp consists of three longitudinal elements laid side-by-side on the
    main road:

    1. **Main road** (``build_freeway_main_road`` or ``build_urban_main_road``):
       Spans from ``main_in`` to ``main_out`` with a boundary gap on the ramp
       side marking the taper and parallel sections.
    2. **Auxiliary lane**: A full-width lane that runs parallel to the main road
       (``parallel_length``) and then tapers to/from zero width
       (``taper_length``).  For exit, taper is at the upstream end; for
       entrance, taper is at the downstream end.
    3. **Connector lane**: A bezier-curved single lane connecting the auxiliary
       lane tip to the ramp endpoint.

    Args:
        kind: ``"exit"`` (traffic leaves main road) or ``"entrance"``
            (traffic joins main road).
        main_road_type: ``"freeway"`` for a one-way carriageway;
            ``"urban"`` for a two-way road with a backward direction.
        ramp_side: Side of the main road where the ramp attaches.
            Only ``"right"`` is supported for urban type.
        main_start_point: Upstream main-road point.
        main_start_heading: Upstream main-road heading.
        main_end_point: Downstream main-road point.
        main_end_heading: Downstream main-road heading.
        ramp_point: Ramp endpoint.
        ramp_heading: Ramp endpoint heading.
        main_lane_count: Number of main-road lanes.
        backward_lane_count: Number of backward lanes; ignored for freeway.
        lane_width: Lane width in metres.
        main_speed_limit: Main-road speed limit.
        ramp_speed_limit: Ramp speed limit.
        taper_length: Longitudinal length of the auxiliary-lane taper zone.
        parallel_length: Longitudinal length of the full-width auxiliary lane
            running parallel to the main road.
        step_size: Reference-line sampling interval in metres.

    Returns:
        Draft with main and ramp interfaces, plus backward interfaces for
        an urban two-way main road.
    """
    lane_count = int(main_lane_count)
    lane_w = float(lane_width)
    main_speed = float(main_speed_limit)
    ramp_speed = float(ramp_speed_limit)
    if lane_count < 1:
        raise ValueError("main_lane_count must be at least 1")
    if lane_w <= 0.0:
        raise ValueError("lane_width must be positive")
    if main_road_type == "urban" and int(backward_lane_count) < 1:
        raise ValueError("backward_lane_count must be at least 1 for an urban ramp")

    center_pts = fit_reference_line(
        main_start_point, main_start_heading, main_end_point, main_end_heading, step_size
    )

    if main_road_type == "freeway":
        total_half_width = lane_count * lane_w / 2.0
        ramp_edge_offset = -total_half_width if ramp_side == "right" else total_half_width
    else:
        ramp_edge_offset = -lane_count * lane_w

    boundary_preview = polyline.offset(center_pts, ramp_edge_offset)
    boundary_length = polyline.arc_length(boundary_preview)
    ramp_s = polyline.project_arc_length(boundary_preview, spatial.as_point(ramp_point))

    parallel_s_start, parallel_s_end, taper_s_start, taper_s_end, edge_gap = plan_ramp_intervals(
        kind, ramp_s, boundary_length, taper_length, parallel_length
    )

    if main_road_type == "freeway":
        main_section = build_freeway_main_road(
            center_pts, lane_count, lane_w, main_speed, 0, step_size, ramp_side, edge_gap
        )
    else:
        main_section = build_urban_main_road(
            center_pts, lane_count, backward_lane_count, lane_w, main_speed, 0, step_size, edge_gap
        )

    lanes = list(main_section.lanes)
    roadlines = list(main_section.roadlines)
    forward_lanes = main_section.forward_lanes
    backward_lanes = main_section.backward_lanes
    attach_boundary = main_section.attach_boundary
    attach_lane = main_section.attach_lane
    id_counter = main_section.id_counter

    aux_geom = build_aux_lane_geometry(
        kind,
        attach_boundary,
        taper_s_start,
        taper_s_end,
        parallel_s_start,
        parallel_s_end,
        step_size,
        lane_w,
        ramp_side,
        ramp_point,
        ramp_heading,
    )

    connector_center = connect_bezier(
        aux_geom.connector_start,
        aux_geom.connector_start_heading,
        aux_geom.connector_end,
        aux_geom.connector_end_heading,
        step_size,
    )

    if ramp_side == "right":
        aux_left, aux_right = aux_geom.aux_inner, aux_geom.aux_outer
        aux_left_marking = get_roadline_render_kwargs(ramp_marking_token("aux_left"))
        aux_right_marking = get_roadline_render_kwargs(ramp_marking_token("aux_right"))
    else:
        aux_left, aux_right = aux_geom.aux_outer, aux_geom.aux_inner
        aux_left_marking = get_roadline_render_kwargs(ramp_marking_token("aux_right"))
        aux_right_marking = get_roadline_render_kwargs(ramp_marking_token("aux_left"))

    aux_left_roadline = build_roadline_from_points(
        id_=id_counter,
        points=aux_left,
        marking_kwargs=aux_left_marking,
        custom_tags={"module": "ramp", "segment": aux_geom.aux_tag, "side": "left"},
    )
    id_counter += 1

    aux_right_roadline = build_roadline_from_points(
        id_=id_counter,
        points=aux_right,
        marking_kwargs=aux_right_marking,
        custom_tags={"module": "ramp", "segment": aux_geom.aux_tag, "side": "right"},
    )
    id_counter += 1

    aux_lane = build_lane_from_boundaries(
        id_=id_counter,
        left_points=aux_left,
        right_points=aux_right,
        left_roadline_ids=aux_left_roadline.id_,
        right_roadline_ids=aux_right_roadline.id_,
        speed_limit=ramp_speed,
        centerline=centerline_from_boundaries(aux_left, aux_right),
        custom_tags={"module": "ramp"},
    )
    id_counter += 1

    lanes.append(aux_lane)
    roadlines.extend([aux_left_roadline, aux_right_roadline])

    connector_lane, connector_roadlines, id_counter = build_single_lane_from_center(
        connector_center,
        lane_w,
        ramp_speed,
        get_roadline_render_kwargs(ramp_marking_token("left_edge")),
        get_roadline_render_kwargs(ramp_marking_token("right_edge")),
        id_counter,
        tags={
            "module": "ramp",
            "kind": kind,
            "main_road_type": main_road_type,
            "ramp_side": ramp_side,
            "segment": aux_geom.connector_tag,
        },
    )
    lanes.append(connector_lane)
    roadlines.extend(connector_roadlines)

    areas: list[Area] = []
    gore_length = 25.0

    if kind == "exit":
        gore_s_start = parallel_s_end
        gore_s_end = min(parallel_s_end + gore_length, boundary_length)
    else:
        gore_s_end = parallel_s_start
        gore_s_start = max(parallel_s_start - gore_length, 0.0)

    if gore_s_end > gore_s_start:
        n_gore = max(5, int(gore_length / step_size))
        gore_main_pts, _, _ = polyline.sample_uniformly(
            attach_boundary, gore_s_start, gore_s_end, n_gore
        )
        connector_side = (
            connector_lane.left_side if ramp_side == "right" else connector_lane.right_side
        )
        connector_inner_pts = np.array(connector_side.coords)

        n = min(len(gore_main_pts), len(connector_inner_pts))
        if n >= 3:
            gore_ramp_pts = connector_inner_pts[:n] if kind == "exit" else connector_inner_pts[-n:]
            gore_polygon_pts = np.vstack([gore_main_pts[:n], gore_ramp_pts[::-1]])
            areas.append(
                Area(
                    id_=str(id_counter),
                    geometry=Polygon(gore_polygon_pts),
                    type_="multipolygon",
                    subtype="gore",
                    color="none",
                    custom_tags={"module": "ramp", "role": "gore_island"},
                )
            )
            id_counter += 1

    if ramp_side == "right":
        main_to_aux_rel, aux_to_main_rel = (
            LaneRelationship.RIGHT_NEIGHBOR,
            LaneRelationship.LEFT_NEIGHBOR,
        )
    else:
        main_to_aux_rel, aux_to_main_rel = (
            LaneRelationship.LEFT_NEIGHBOR,
            LaneRelationship.RIGHT_NEIGHBOR,
        )
    attach_lane.add_related_lane(aux_lane.id_, main_to_aux_rel)
    aux_lane.add_related_lane(attach_lane.id_, aux_to_main_rel)

    if kind == "exit":
        link_lanes(attach_lane, aux_lane)
        link_lanes(aux_lane, connector_lane)
    else:
        link_lanes(connector_lane, aux_lane)
        link_lanes(aux_lane, attach_lane)

    forward_ids = tuple(lane.id_ for lane in forward_lanes)
    backward_ids = tuple(lane.id_ for lane in backward_lanes)
    ramp_ids = (connector_lane.id_,)

    ramp_name = "ramp_out" if kind == "exit" else "ramp_in"
    interfaces = {
        "main_in": build_lane_interface(
            main_start_point, main_start_heading, lane_count, lane_w, main_speed, "in", forward_ids
        ),
        "main_out": build_lane_interface(
            main_end_point, main_end_heading, lane_count, lane_w, main_speed, "out", forward_ids
        ),
        ramp_name: build_lane_interface(
            ramp_point,
            ramp_heading,
            1,
            lane_w,
            ramp_speed,
            "out" if kind == "exit" else "in",
            ramp_ids,
        ),
    }

    if main_road_type == "urban":
        interfaces["backward_in"] = build_lane_interface(
            main_end_point,
            main_end_heading + np.pi,
            backward_lane_count,
            lane_w,
            main_speed,
            "in",
            backward_ids,
        )
        interfaces["backward_out"] = build_lane_interface(
            main_start_point,
            main_start_heading + np.pi,
            backward_lane_count,
            lane_w,
            main_speed,
            "out",
            backward_ids,
        )

    return DraftMap.from_elements(
        lanes=lanes, roadlines=roadlines, interfaces=interfaces, next_id=id_counter, areas=areas
    )


class _RampBase:
    """Shared initialisation for :class:`ExitRamp` and :class:`EntranceRamp`.

    Attributes:
        main_road_type: ``"freeway"`` for a one-way carriageway; ``"urban"``
            for a two-way road with a backward direction.
        ramp_side: Side of the main road where the ramp attaches (``"left"``
            or ``"right"``). Urban ramps support ``"right"`` only.
        backward_lane_count: Number of backward lanes; ignored when
            ``main_road_type`` is ``"freeway"``.
        taper_length: Longitudinal length of the auxiliary lane taper in metres.
        parallel_length: Longitudinal length of the full-width auxiliary lane
            running parallel to the main road in metres.
        step_size: Reference-line sampling interval in metres.
    """

    def __init__(
        self,
        main_road_type: MainRoadType = "freeway",
        ramp_side: RampSide = "right",
        backward_lane_count: int = 1,
        taper_length: float = 50.0,
        parallel_length: float = 60.0,
        step_size: float = 0.5,
    ) -> None:
        """Initialise the generator.

        Args:
            main_road_type: ``"freeway"`` or ``"urban"``.
            ramp_side: Side where the ramp attaches. Only ``"right"`` is
                supported for ``"urban"`` type.
            backward_lane_count: Number of backward lanes; ignored for freeway.
            taper_length: Auxiliary lane taper length in metres.
            parallel_length: Auxiliary lane parallel length in metres.
            step_size: Reference-line sampling interval in metres.

        Raises:
            ValueError: If ``main_road_type`` is ``"urban"`` and ``ramp_side``
                is ``"left"``, or any length parameter is non-positive.
        """
        if main_road_type not in ("freeway", "urban"):
            raise ValueError("main_road_type must be 'freeway' or 'urban'.")
        if main_road_type == "urban" and ramp_side != "right":
            raise ValueError("urban ramp currently supports only ramp_side='right'.")
        if taper_length <= 0.0:
            raise ValueError("taper_length must be positive.")
        if parallel_length <= 0.0:
            raise ValueError("parallel_length must be positive.")
        if step_size <= 0.0:
            raise ValueError("step_size must be positive.")
        self.main_road_type = main_road_type
        self.ramp_side = ramp_side
        self.backward_lane_count = backward_lane_count
        self.taper_length = taper_length
        self.parallel_length = parallel_length
        self.step_size = step_size


class ExitRamp(_RampBase):
    """Exit ramp generator where traffic peels off from the main road.

    See :class:`_RampBase` for all shared attributes.
    """

    def build(
        self,
        main_start_point: np.ndarray,
        main_start_heading: float,
        main_end_point: np.ndarray,
        main_end_heading: float,
        ramp_end_point: np.ndarray,
        ramp_end_heading: float,
        main_lane_count: int,
        lane_width: float = 3.5,
        main_speed_limit: float = 80.0,
        ramp_speed_limit: float = 40.0,
    ) -> DraftMap:
        """Build an exit ramp from explicit endpoint poses."""
        return _build_ramp(
            kind="exit",
            main_road_type=self.main_road_type,
            ramp_side=self.ramp_side,
            main_start_point=np.asarray(main_start_point, dtype=float),
            main_start_heading=float(main_start_heading),
            main_end_point=np.asarray(main_end_point, dtype=float),
            main_end_heading=float(main_end_heading),
            ramp_point=np.asarray(ramp_end_point, dtype=float),
            ramp_heading=float(ramp_end_heading),
            main_lane_count=main_lane_count,
            backward_lane_count=self.backward_lane_count,
            lane_width=lane_width,
            main_speed_limit=main_speed_limit,
            ramp_speed_limit=ramp_speed_limit,
            taper_length=self.taper_length,
            parallel_length=self.parallel_length,
            step_size=self.step_size,
        )


class EntranceRamp(_RampBase):
    """Entrance ramp generator where traffic merges onto the main road.

    See :class:`_RampBase` for all shared attributes.
    """

    def build(
        self,
        main_start_point: np.ndarray,
        main_start_heading: float,
        main_end_point: np.ndarray,
        main_end_heading: float,
        ramp_start_point: np.ndarray,
        ramp_start_heading: float,
        main_lane_count: int,
        lane_width: float = 3.5,
        main_speed_limit: float = 80.0,
        ramp_speed_limit: float = 40.0,
    ) -> DraftMap:
        """Build an entrance ramp from explicit endpoint poses."""
        return _build_ramp(
            kind="entrance",
            main_road_type=self.main_road_type,
            ramp_side=self.ramp_side,
            main_start_point=np.asarray(main_start_point, dtype=float),
            main_start_heading=float(main_start_heading),
            main_end_point=np.asarray(main_end_point, dtype=float),
            main_end_heading=float(main_end_heading),
            ramp_point=np.asarray(ramp_start_point, dtype=float),
            ramp_heading=float(ramp_start_heading),
            main_lane_count=main_lane_count,
            backward_lane_count=self.backward_lane_count,
            lane_width=lane_width,
            main_speed_limit=main_speed_limit,
            ramp_speed_limit=ramp_speed_limit,
            taper_length=self.taper_length,
            parallel_length=self.parallel_length,
            step_size=self.step_size,
        )
