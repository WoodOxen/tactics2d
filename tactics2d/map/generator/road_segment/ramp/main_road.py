# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Build ramp main-road lane sections."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tactics2d.geometry import polyline
from tactics2d.map.element import Lane, RoadLine
from tactics2d.map.generator.rules.lane_marking_rules import (
    get_roadline_render_kwargs,
    one_way_boundary_token,
    two_way_backward_token,
    two_way_centerline_token,
    two_way_forward_token,
)

from ..boundary import boundary_offset
from ..elements import (
    build_lane_with_markings,
    build_parallel_lanes,
    build_roadline_from_points,
    build_segmented_roadline,
)
from .layout import RampSide


@dataclass
class _MainRoadSection:
    """Internal geometry result from main-road builders used by ramp generators.

    Attributes:
        lanes: All generated Lane objects (forward + backward).
        roadlines: All generated RoadLine objects.
        forward_lanes: Forward-direction lanes only.
        backward_lanes: Backward-direction lanes; empty for freeway type.
        attach_boundary: Edge boundary polyline adjacent to the ramp.
        attach_lane: The forward lane directly adjacent to the ramp.
        id_counter: Next available id counter.
    """

    lanes: list[Lane]
    roadlines: list[RoadLine]
    forward_lanes: list[Lane]
    backward_lanes: list[Lane]
    attach_boundary: np.ndarray
    attach_lane: Lane
    id_counter: int


def build_freeway_main_road(
    center_pts: np.ndarray,
    lane_count: int,
    lane_width: float,
    speed_limit: float,
    id_counter: int,
    step_size: float,
    ramp_side: RampSide,
    edge_gap: tuple[float, float] | None = None,
) -> _MainRoadSection:
    """Build a one-way freeway mainline from a carriageway reference line.

    Args:
        center_pts: Sampled carriageway centerline points.
        lane_count: Number of forward lanes.
        lane_width: Width per lane in metres.
        speed_limit: Speed limit in km/h.
        id_counter: Starting id counter.
        step_size: Sampling interval used for segmented boundary roadlines.
        ramp_side: Side where the ramp auxiliary lane attaches; the boundary on
            that side receives the ``edge_gap`` opening.
        ramp_side: Side where the ramp auxiliary lane attaches; the boundary on
            that side receives the ``edge_gap`` opening.
        edge_gap: ``(start_s, end_s)`` gap interval on the ramp-side outer edge,
            or ``None`` for a solid edge.

    Returns:
        Main-road geometry with an empty ``backward_lanes`` collection.
    """
    roadlines: list[RoadLine] = []

    boundary_count = lane_count + 1
    boundary_pts = [
        polyline.offset(center_pts, boundary_offset(i, lane_count, lane_width))
        for i in range(boundary_count)
    ]
    boundary_line_ids: list[list[str]] = []
    main_tags = {
        "module": "ramp",
        "submodule": "main",
        "main_road_type": "freeway",
        "direction": "forward",
    }

    for boundary_idx, pts in enumerate(boundary_pts):
        is_left_edge = boundary_idx == 0
        is_right_edge = boundary_idx == lane_count

        marking_kwargs = get_roadline_render_kwargs(
            one_way_boundary_token(boundary_idx, boundary_count)
        )
        if is_left_edge:
            side = "left"
            gap = edge_gap if ramp_side == "left" else None
        elif is_right_edge:
            side = "right"
            gap = edge_gap if ramp_side == "right" else None
        else:
            side = "interior"
            gap = None

        generated_roadlines, generated_ids, id_counter = build_segmented_roadline(
            pts,
            gap,
            marking_kwargs,
            id_counter,
            step_size,
            {**main_tags, "boundary_index": boundary_idx, "side": side},
        )
        roadlines.extend(generated_roadlines)
        boundary_line_ids.append(generated_ids)

    lanes, id_counter = build_parallel_lanes(
        id_counter, boundary_pts, boundary_line_ids, speed_limit=speed_limit, custom_tags=main_tags
    )

    if ramp_side == "right":
        attach_boundary = boundary_pts[-1]
        attach_lane = lanes[-1]
    else:
        attach_boundary = boundary_pts[0]
        attach_lane = lanes[0]

    return _MainRoadSection(
        lanes=lanes,
        roadlines=roadlines,
        forward_lanes=lanes,
        backward_lanes=[],
        attach_boundary=attach_boundary,
        attach_lane=attach_lane,
        id_counter=id_counter,
    )


def build_urban_main_road(
    center_pts: np.ndarray,
    forward_lane_count: int,
    backward_lane_count: int,
    lane_width: float,
    speed_limit: float,
    id_counter: int,
    step_size: float,
    edge_gap: tuple[float, float] | None = None,
) -> _MainRoadSection:
    """Build a two-way urban main road from a centerline.

    Args:
        center_pts: Sampled carriageway centerline points.
        forward_lane_count: Number of forward (ramp-side) lanes.
        backward_lane_count: Number of backward lanes on the opposite side.
        lane_width: Width per lane in metres.
        speed_limit: Speed limit in km/h.
        id_counter: Starting id counter.
        step_size: Sampling interval used for segmented boundary roadlines.
        edge_gap: ``(start_s, end_s)`` gap interval on the ramp-side forward
            outer edge, or ``None`` for a solid edge.

    Returns:
        Main-road geometry with forward and backward lanes populated.
    """
    roadlines: list[RoadLine] = []
    main_tags = {"module": "ramp", "submodule": "main", "main_road_type": "urban"}
    forward_tags = {**main_tags, "direction": "forward"}
    backward_tags = {**main_tags, "direction": "backward"}

    center_roadline = build_roadline_from_points(
        id_=id_counter,
        points=center_pts,
        marking_kwargs=get_roadline_render_kwargs(
            two_way_centerline_token(forward_lane_count, backward_lane_count, no_passing=True)
        ),
        custom_tags={**main_tags, "marking_role": "centerline", "boundary_index": 0},
    )
    id_counter += 1
    roadlines.append(center_roadline)

    forward_boundary_pts = [
        polyline.offset(center_pts, -i * lane_width) for i in range(forward_lane_count + 1)
    ]
    forward_boundary_line_ids: list[list[str]] = [[center_roadline.id_]]

    for boundary_idx in range(1, forward_lane_count + 1):
        pts = forward_boundary_pts[boundary_idx]
        is_outer_edge = boundary_idx == forward_lane_count
        marking_kwargs = get_roadline_render_kwargs(
            two_way_forward_token(boundary_idx - 1, forward_lane_count, "right")
        )

        generated_roadlines, generated_ids, id_counter = build_segmented_roadline(
            pts,
            edge_gap if is_outer_edge else None,
            marking_kwargs,
            id_counter,
            step_size,
            {
                **forward_tags,
                "boundary_index": boundary_idx,
                "side": "right" if is_outer_edge else "interior",
            },
        )
        roadlines.extend(generated_roadlines)
        forward_boundary_line_ids.append(generated_ids)

    forward_lanes, id_counter = build_parallel_lanes(
        id_counter,
        forward_boundary_pts,
        forward_boundary_line_ids,
        speed_limit=speed_limit,
        custom_tags=forward_tags,
    )

    backward_boundary_pts_raw = [
        polyline.offset(center_pts, i * lane_width) for i in range(backward_lane_count + 1)
    ]
    backward_boundary_line_ids: list[list[str]] = [[center_roadline.id_]]

    for boundary_idx in range(1, backward_lane_count + 1):
        pts = backward_boundary_pts_raw[boundary_idx]
        is_outer_edge = boundary_idx == backward_lane_count
        marking_kwargs = get_roadline_render_kwargs(
            two_way_backward_token(boundary_idx - 1, backward_lane_count, "left")
        )

        roadline = build_roadline_from_points(
            id_=id_counter,
            points=pts,
            marking_kwargs=marking_kwargs,
            custom_tags={
                **backward_tags,
                "boundary_index": boundary_idx,
                "side": "left" if is_outer_edge else "interior",
            },
        )
        id_counter += 1
        roadlines.append(roadline)
        backward_boundary_line_ids.append([roadline.id_])

    backward_lanes, id_counter = build_parallel_lanes(
        id_counter,
        [points[::-1] for points in backward_boundary_pts_raw],
        backward_boundary_line_ids,
        speed_limit=speed_limit,
        custom_tags=backward_tags,
        reverse_neighbors=True,
    )

    return _MainRoadSection(
        lanes=forward_lanes + backward_lanes,
        roadlines=roadlines,
        forward_lanes=forward_lanes,
        backward_lanes=backward_lanes,
        attach_boundary=forward_boundary_pts[-1],
        attach_lane=forward_lanes[-1],
        id_counter=id_counter,
    )


def build_single_lane_from_center(
    center_pts: np.ndarray,
    lane_width: float,
    speed_limit: float,
    left_marking_kwargs: dict,
    right_marking_kwargs: dict,
    id_counter: int,
    tags: dict,
) -> tuple[Lane, list[RoadLine], int]:
    """Build a single lane symmetrically around a centerline.

    Args:
        center_pts: Lane centerline points. Left and right boundaries are offset
            by ``lane_width / 2`` on each side.
        lane_width: Total lane width in metres.
        speed_limit: Speed limit in km/h.
        left_marking_kwargs: Marking style dict for the left boundary RoadLine.
        right_marking_kwargs: Marking style dict for the right boundary RoadLine.
        id_counter: Starting id counter.
        tags: Extra custom_tags merged into all three generated elements.

    Returns:
        Tuple ``(lane, [left_roadline, right_roadline], updated_id_counter)``.
    """
    offset = (lane_width / 2.0) * polyline.left_normals(center_pts)
    return build_lane_with_markings(
        id_counter,
        center_pts + offset,
        center_pts - offset,
        markings=(left_marking_kwargs, right_marking_kwargs),
        boundary_tags=(dict(tags, side="left"), dict(tags, side="right")),
        speed_limit=speed_limit,
        custom_tags=tags,
    )
