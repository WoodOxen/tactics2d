# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Road generator implementation."""

from __future__ import annotations

import numpy as np

from tactics2d.geometry import polyline
from tactics2d.map import DraftMap
from tactics2d.map.element import Lane, LaneRelationship, RoadLine
from tactics2d.map.generator.rules.lane_marking_rules import (
    get_roadline_render_kwargs,
    one_way_boundary_token,
    two_way_backward_token,
    two_way_centerline_token,
    two_way_forward_token,
)

from .boundary import boundary_offset
from .elements import (
    add_ordered_lane_neighbors,
    build_lane_from_boundaries,
    build_roadline_from_points,
)
from .interface import build_lane_interface
from .reference_curve import fit_reference_line


class Road:
    """Generate a road with one or two travel directions.

    Forward and backward lanes share a common centerline reference but are
    offset symmetrically. A double solid or dashed yellow centerline
    separates the two directions; outer edges and interior dividers follow
    the active standard (MUTCD or GB).

    Attributes:
        step_size: Reference-line sampling interval in metres.
    """

    def __init__(self, step_size: float = 0.1) -> None:
        """Initialise the generator.

        Args:
            step_size: Reference-line sampling interval in metres.
        """
        if step_size <= 0.0:
            raise ValueError("step_size must be positive.")
        self.step_size = step_size

    def build(
        self,
        start_point: np.ndarray,
        start_heading: float,
        end_point: np.ndarray,
        end_heading: float,
        forward_lane_count: int,
        backward_lane_count: int = 0,
        lane_width: float = 3.5,
        speed_limit: float = 50.0,
    ) -> DraftMap:
        """Build a road between two endpoint poses.

        Args:
            start_point: Forward entry point in world metres.
            start_heading: Forward entry heading in radians.
            end_point: Forward exit point in world metres.
            end_heading: Forward exit heading in radians.
            forward_lane_count: Forward lane count.
            backward_lane_count: Backward lane count. Zero builds a one-way road.
            lane_width: Lane width in metres.
            speed_limit: Speed limit in km/h.

        Returns:
            Draft with forward interfaces and backward interfaces when requested.
        """
        start_point = np.asarray(start_point, dtype=float)
        start_heading = float(start_heading)
        end_point = np.asarray(end_point, dtype=float)
        end_heading = float(end_heading)
        forward_n = int(forward_lane_count)
        backward_n = int(backward_lane_count)
        lane_w = float(lane_width)
        speed = float(speed_limit)

        if forward_n < 1:
            raise ValueError("forward_lane_count must be >= 1.")
        if backward_n < 0:
            raise ValueError("backward_lane_count must be >= 0.")
        if lane_w <= 0.0:
            raise ValueError("lane_width must be positive.")

        center_pts = fit_reference_line(
            start_point, start_heading, end_point, end_heading, self.step_size
        )

        if backward_n == 0:
            return self._build_one_way(
                center_pts,
                start_point,
                start_heading,
                end_point,
                end_heading,
                lane_n=forward_n,
                lane_width=lane_w,
                speed_limit=speed,
            )

        lanes: list[Lane] = []
        roadlines: list[RoadLine] = []
        id_counter = 0

        center_roadline = build_roadline_from_points(
            id_=id_counter,
            points=center_pts,
            marking_kwargs=get_roadline_render_kwargs(
                two_way_centerline_token(forward_n, backward_n),
                {"module": "road", "role": "centerline", "submodule": "centerline"},
            ),
        )
        id_counter += 1
        roadlines.append(center_roadline)

        forward_boundary_pts: list[np.ndarray] = [center_pts]
        forward_boundary_rls: list[RoadLine] = [center_roadline]

        for i in range(1, forward_n + 1):
            pts = polyline.offset(center_pts, -i * lane_w)
            rl = build_roadline_from_points(
                id_=id_counter,
                points=pts,
                marking_kwargs=get_roadline_render_kwargs(
                    two_way_forward_token(i - 1, forward_n, "right"),
                    {"module": "road", "direction": "forward", "boundary_index": i},
                ),
            )
            id_counter += 1
            roadlines.append(rl)
            forward_boundary_pts.append(pts)
            forward_boundary_rls.append(rl)

        forward_lanes: list[Lane] = []
        for i in range(forward_n):
            lane = build_lane_from_boundaries(
                id_=id_counter,
                left_points=forward_boundary_pts[i],
                right_points=forward_boundary_pts[i + 1],
                left_roadline_ids=forward_boundary_rls[i].id_,
                right_roadline_ids=forward_boundary_rls[i + 1].id_,
                speed_limit=speed,
                custom_tags={"module": "road", "direction": "forward", "lane_index": i},
            )
            id_counter += 1
            forward_lanes.append(lane)
            lanes.append(lane)

        add_ordered_lane_neighbors(forward_lanes)

        backward_boundary_pts: list[np.ndarray] = [center_pts[::-1]]
        backward_boundary_rls: list[RoadLine] = [center_roadline]

        for i in range(1, backward_n + 1):
            pts = polyline.offset(center_pts, i * lane_w)[::-1]
            rl = build_roadline_from_points(
                id_=id_counter,
                points=pts,
                marking_kwargs=get_roadline_render_kwargs(
                    two_way_backward_token(i - 1, backward_n, "left"),
                    {"module": "road", "direction": "backward", "boundary_index": i},
                ),
            )
            id_counter += 1
            roadlines.append(rl)
            backward_boundary_pts.append(pts)
            backward_boundary_rls.append(rl)

        backward_lanes: list[Lane] = []
        for i in range(backward_n):
            lane = build_lane_from_boundaries(
                id_=id_counter,
                left_points=backward_boundary_pts[i],
                right_points=backward_boundary_pts[i + 1],
                left_roadline_ids=backward_boundary_rls[i].id_,
                right_roadline_ids=backward_boundary_rls[i + 1].id_,
                speed_limit=speed,
                custom_tags={"module": "road", "direction": "backward", "lane_index": i},
            )
            id_counter += 1
            backward_lanes.append(lane)
            lanes.append(lane)

        add_ordered_lane_neighbors(
            backward_lanes,
            left_relationship=LaneRelationship.RIGHT_NEIGHBOR,
            right_relationship=LaneRelationship.LEFT_NEIGHBOR,
        )

        forward_ids = tuple(lane.id_ for lane in forward_lanes)
        backward_ids = tuple(lane.id_ for lane in backward_lanes)

        interfaces = {
            "forward_in": build_lane_interface(
                start_point, start_heading, forward_n, lane_w, speed, "in", forward_ids
            ),
            "forward_out": build_lane_interface(
                end_point, end_heading, forward_n, lane_w, speed, "out", forward_ids
            ),
            "backward_in": build_lane_interface(
                end_point, end_heading + np.pi, backward_n, lane_w, speed, "in", backward_ids
            ),
            "backward_out": build_lane_interface(
                start_point, start_heading + np.pi, backward_n, lane_w, speed, "out", backward_ids
            ),
        }

        return DraftMap.from_elements(
            lanes=lanes, roadlines=roadlines, interfaces=interfaces, next_id=id_counter
        )

    @staticmethod
    def _build_one_way(
        center_points,
        start_point,
        start_heading,
        end_point,
        end_heading,
        *,
        lane_n,
        lane_width,
        speed_limit,
    ):
        boundary_points = [
            polyline.offset(center_points, boundary_offset(index, lane_n, lane_width))
            for index in range(lane_n + 1)
        ]
        roadlines = []
        counter = 0
        for index, points in enumerate(boundary_points):
            roadlines.append(
                build_roadline_from_points(
                    counter,
                    points,
                    marking_kwargs=get_roadline_render_kwargs(
                        one_way_boundary_token(index, lane_n + 1),
                        {"module": "road", "boundary_index": index},
                    ),
                )
            )
            counter += 1
        lanes = []
        for index in range(lane_n):
            lanes.append(
                build_lane_from_boundaries(
                    counter,
                    boundary_points[index],
                    boundary_points[index + 1],
                    roadlines[index].id_,
                    roadlines[index + 1].id_,
                    speed_limit=speed_limit,
                    custom_tags={"module": "road", "direction": "forward", "lane_index": index},
                )
            )
            counter += 1
        add_ordered_lane_neighbors(lanes)
        ids = tuple(lane.id_ for lane in lanes)
        interfaces = {
            "in": build_lane_interface(
                start_point, start_heading, lane_n, lane_width, speed_limit, "in", ids
            ),
            "out": build_lane_interface(
                end_point, end_heading, lane_n, lane_width, speed_limit, "out", ids
            ),
        }
        return DraftMap.from_elements(
            lanes=lanes, roadlines=roadlines, interfaces=interfaces, next_id=counter
        )
