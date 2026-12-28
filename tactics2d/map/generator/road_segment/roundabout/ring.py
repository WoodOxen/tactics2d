# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Build roundabout rings and arm openings."""

from __future__ import annotations

from typing import Any

import numpy as np

from tactics2d.geometry import spatial
from tactics2d.map.element import Lane, RoadLine
from tactics2d.map.generator.rules.lane_marking_rules import (
    get_roadline_render_kwargs,
    roundabout_marking_token,
)

from ..elements import (
    add_ordered_lane_neighbors,
    build_lane_from_boundaries,
    build_roadline_from_points,
    link_lanes,
)
from ..reference_curve import sample_arc


def _ring_arc_points(
    center: np.ndarray,
    radius: float,
    start_angle: float,
    end_angle: float,
    clockwise: bool = True,
    step_size: float = 0.1,
) -> np.ndarray:
    """Sample a circular arc between two angular positions.

    Args:
        center: Circle centre in world coordinates.
        radius: Circle radius in metres.
        start_angle: Start polar angle in radians.
        end_angle: End polar angle in radians.
        clockwise: When ``True`` the arc runs clockwise (the default for
            roundabout ring road lanes in standard driving conventions).
        step_size: Desired sampling interval in metres.

    Returns:
        Sampled arc points with shape ``(N, 2)``.
    """
    center = np.asarray(center, dtype=float)
    radius = float(radius)

    if clockwise:
        delta = (float(start_angle) - float(end_angle)) % (2.0 * np.pi)
        start_heading = float(start_angle) - np.pi / 2.0
    else:
        delta = (float(end_angle) - float(start_angle)) % (2.0 * np.pi)
        start_heading = float(start_angle) + np.pi / 2.0

    if delta < 1e-6:
        delta = 2.0 * np.pi

    start_pt = center + radius * np.array([np.cos(start_angle), np.sin(start_angle)], dtype=float)

    pts, _ = sample_arc(
        start_point=start_pt,
        start_heading=start_heading,
        angle=delta,
        radius=radius,
        clockwise=clockwise,
        step_size=step_size,
    )

    return pts


def roundabout_junction_shape(
    center: np.ndarray, radius: float, step_size: float
) -> list[tuple[float, float]]:
    """Create a closed circular polygon for the roundabout central island.

    Args:
        center: Circle centre in world coordinates.
        radius: Central-island radius in metres.
        step_size: Desired arc sampling interval in metres (used to compute
            the number of polygon vertices).

    Returns:
        Closed polygon vertex list as ``[(x, y), ...]`` with the first point
        repeated at the end.
    """
    n = max(64, int(2.0 * np.pi * radius / max(step_size, 1e-6)))
    angles = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)

    pts = [
        (float(center[0] + radius * np.cos(angle)), float(center[1] + radius * np.sin(angle)))
        for angle in angles
    ]
    pts.append(pts[0])

    return pts


def arm_opening_half_angle(arm: dict[str, Any], outer_ring_radius: float) -> float:
    """Return the circular opening half-angle induced by an arm throat width.

    The opening contains both directional carriageways and their splitter
    island.  Its half-angle is the angle subtended by half of that total width;
    using a one-direction width and then expanding it again pushes contacts
    into adjacent quadrants on multilane arms.

    Args:
        arm: Normalised arm record with directional lane counts and a lane width.
        outer_ring_radius: Outer edge radius of the ring road in metres.

    Returns:
        Half-angle in radians subtended by the arm throat on the outer ring.
    """
    lane_width = float(arm["lane_width"])
    splitter_half_width = float(arm.get("splitter_half_width", max(1.25, 0.4 * lane_width)))
    throat_width = (
        int(arm["incoming_lane_count"]) + int(arm["outgoing_lane_count"])
    ) * lane_width + 2.0 * splitter_half_width

    if outer_ring_radius <= 1e-9:
        return np.pi / 8.0

    ratio = float(np.clip(0.5 * throat_width / outer_ring_radius, 1e-6, 0.95))
    return float(np.arcsin(ratio))


def build_ring_sections(
    *,
    center: np.ndarray,
    arms: list[dict[str, Any]],
    sorted_arm_indices: list[int],
    opening_half_angles: list[float],
    ring_radius: float,
    ring_lane_count: int,
    lane_width: float,
    speed_limit: float,
    step_size: float,
    id_counter: int,
) -> tuple[list[Lane], list[RoadLine], dict[tuple[int, int, int], Lane], int]:
    """Build circulating lanes between consecutive arm openings."""
    lanes: list[Lane] = []
    roadlines: list[RoadLine] = []
    lanes_by_section: dict[tuple[int, int, int], Lane] = {}

    for section_index, current_arm in enumerate(sorted_arm_indices):
        next_arm = sorted_arm_indices[(section_index + 1) % len(sorted_arm_indices)]
        start_angle = (
            float(arms[current_arm]["heading_outward"]) % (2.0 * np.pi)
            + opening_half_angles[current_arm]
        )
        end_angle = (
            float(arms[next_arm]["heading_outward"]) % (2.0 * np.pi) - opening_half_angles[next_arm]
        )
        section_lanes: list[Lane] = []

        for lane_index in range(ring_lane_count):
            inner_arc = _ring_arc_points(
                center,
                ring_radius + lane_index * lane_width,
                start_angle,
                end_angle,
                clockwise=False,
                step_size=step_size,
            )
            outer_arc = _ring_arc_points(
                center,
                ring_radius + (lane_index + 1) * lane_width,
                start_angle,
                end_angle,
                clockwise=False,
                step_size=step_size,
            )
            center_arc = _ring_arc_points(
                center,
                ring_radius + (lane_index + 0.5) * lane_width,
                start_angle,
                end_angle,
                clockwise=False,
                step_size=step_size,
            )
            boundary_lines = []
            for side, points, role in (
                (
                    "outer",
                    outer_arc,
                    "ring_outer" if lane_index == ring_lane_count - 1 else "ring_interior",
                ),
                ("inner", inner_arc, "ring_inner" if lane_index == 0 else "ring_interior"),
            ):
                roadline = build_roadline_from_points(
                    id_=id_counter,
                    points=points,
                    marking_kwargs=get_roadline_render_kwargs(
                        roundabout_marking_token(role),
                        {
                            "segment": section_index,
                            "ring_lane_index": lane_index,
                            "side": side,
                            "render_width": 0.6,
                        },
                    ),
                )
                id_counter += 1
                roadlines.append(roadline)
                boundary_lines.append(roadline)

            lane = build_lane_from_boundaries(
                id_=id_counter,
                left_points=inner_arc,
                right_points=outer_arc,
                left_roadline_ids=boundary_lines[1].id_,
                right_roadline_ids=boundary_lines[0].id_,
                speed_limit=speed_limit,
                centerline=center_arc,
                custom_tags={
                    "module": "roundabout",
                    "segment": section_index,
                    "ring_lane_index": lane_index,
                    "from_arm": current_arm,
                    "to_arm": next_arm,
                },
            )
            id_counter += 1
            lanes.append(lane)
            section_lanes.append(lane)
            lanes_by_section[(current_arm, next_arm, lane_index)] = lane

        add_ordered_lane_neighbors(section_lanes)

    return lanes, roadlines, lanes_by_section, id_counter


def build_ring_openings(
    *,
    center: np.ndarray,
    arms: list[dict[str, Any]],
    sorted_arm_indices: list[int],
    opening_half_angles: list[float],
    entry_offsets: list[float],
    exit_offsets: list[float],
    entry_contact_angles: dict[tuple[int, int], float],
    exit_contact_angles: dict[tuple[int, int], float],
    entry_lanes: dict[tuple[int, int], Lane],
    exit_lanes: dict[tuple[int, int], Lane],
    ring_lanes: dict[tuple[int, int, int], Lane],
    ring_radius: float,
    ring_lane_count: int,
    lane_width: float,
    speed_limit: float,
    step_size: float,
    id_counter: int,
) -> tuple[list[Lane], list[RoadLine], int]:
    """Build circulating lane pieces across arm openings and connect them."""
    lanes: list[Lane] = []
    roadlines: list[RoadLine] = []
    positions = {arm_index: position for position, arm_index in enumerate(sorted_arm_indices)}

    for arm_index, arm in enumerate(arms):
        position = positions[arm_index]
        previous_arm = sorted_arm_indices[(position - 1) % len(sorted_arm_indices)]
        next_arm = sorted_arm_indices[(position + 1) % len(sorted_arm_indices)]
        arm_angle = float(arm["heading_outward"]) % (2.0 * np.pi)
        opening_groups: list[list[Lane]] = [[], [], []]

        for lane_index in range(ring_lane_count):
            split_angles = (
                arm_angle - opening_half_angles[arm_index],
                exit_contact_angles.get(
                    (arm_index, lane_index), arm_angle - exit_offsets[arm_index]
                ),
                entry_contact_angles.get(
                    (arm_index, lane_index), arm_angle + entry_offsets[arm_index]
                ),
                arm_angle + opening_half_angles[arm_index],
            )
            previous_ring = ring_lanes[(previous_arm, arm_index, lane_index)]
            following_ring = ring_lanes[(arm_index, next_arm, lane_index)]
            opening_lanes: list[Lane] = []

            for part, (start_angle, end_angle) in enumerate(
                zip(split_angles[:-1], split_angles[1:])
            ):
                inner_arc = _ring_arc_points(
                    center,
                    ring_radius + lane_index * lane_width,
                    start_angle,
                    end_angle,
                    clockwise=False,
                    step_size=step_size,
                )
                outer_arc = _ring_arc_points(
                    center,
                    ring_radius + (lane_index + 1) * lane_width,
                    start_angle,
                    end_angle,
                    clockwise=False,
                    step_size=step_size,
                )
                center_arc = _ring_arc_points(
                    center,
                    ring_radius + (lane_index + 0.5) * lane_width,
                    start_angle,
                    end_angle,
                    clockwise=False,
                    step_size=step_size,
                )
                boundary_lines = []
                for side, points, role in (
                    (
                        "outer",
                        outer_arc,
                        "ring_outer" if lane_index == ring_lane_count - 1 else "ring_interior",
                    ),
                    ("inner", inner_arc, "ring_inner" if lane_index == 0 else "ring_interior"),
                ):
                    roadline = build_roadline_from_points(
                        id_=id_counter,
                        points=points,
                        marking_kwargs=get_roadline_render_kwargs(
                            roundabout_marking_token(role),
                            {
                                "arm": arm_index,
                                "opening_part": part,
                                "ring_lane_index": lane_index,
                                "side": side,
                                "render_width": 0.6,
                            },
                        ),
                    )
                    id_counter += 1
                    roadlines.append(roadline)
                    boundary_lines.append(roadline)

                lane = build_lane_from_boundaries(
                    id_=id_counter,
                    left_points=inner_arc,
                    right_points=outer_arc,
                    left_roadline_ids=boundary_lines[1].id_,
                    right_roadline_ids=boundary_lines[0].id_,
                    speed_limit=speed_limit,
                    centerline=center_arc,
                    custom_tags={
                        "module": "roundabout",
                        "type": "opening",
                        "arm": arm_index,
                        "opening_part": part,
                        "ring_lane_index": lane_index,
                    },
                )
                id_counter += 1
                lanes.append(lane)
                opening_lanes.append(lane)
                opening_groups[part].append(lane)

            before, middle, after = opening_lanes
            link_lanes(previous_ring, before)
            link_lanes(before, middle)
            link_lanes(middle, after)
            link_lanes(after, following_ring)
            if (arm_index, lane_index) in entry_lanes:
                link_lanes(entry_lanes[(arm_index, lane_index)], after)
            if (arm_index, lane_index) in exit_lanes:
                link_lanes(before, exit_lanes[(arm_index, lane_index)])

        for group in opening_groups:
            add_ordered_lane_neighbors(group)

    return lanes, roadlines, id_counter


def _ray_circle_intersection(
    start: np.ndarray, direction: np.ndarray, center: np.ndarray, radius: float
) -> np.ndarray:
    """Return the nearest forward intersection of a ray with a circle.

    Args:
        start: Ray origin in world coordinates.
        direction: Ray direction vector (need not be normalised).
        center: Circle centre in world coordinates.
        radius: Circle radius in metres.

    Returns:
        Intersection point ``(x, y)``. Returns ``start`` when there is no
        forward intersection or the direction vector is degenerate.
    """
    start = np.asarray(start, dtype=float)
    direction = np.asarray(direction, dtype=float)
    center = np.asarray(center, dtype=float)

    norm = float(np.linalg.norm(direction))
    if norm < 1e-9:
        return start.copy()

    direction = direction / norm
    p = start - center

    b = 2.0 * float(np.dot(p, direction))
    c = float(np.dot(p, p) - radius * radius)

    discriminant = b * b - 4.0 * c
    if discriminant < 0.0:
        return start.copy()

    sqrt_discriminant = float(np.sqrt(discriminant))
    t1 = (-b - sqrt_discriminant) / 2.0
    t2 = (-b + sqrt_discriminant) / 2.0

    candidates = [t for t in (t1, t2) if t >= 0.0]
    if not candidates:
        return start.copy()

    t = min(candidates)
    return start + t * direction


def build_arm_outer_edge_roadlines(
    center: np.ndarray, arm: dict[str, Any], arm_idx: int, outer_ring_radius: float, id_counter: int
) -> tuple[list[RoadLine], int]:
    """Create short visible road-edge lines at the junction between an arm and the ring.

    The lines run along the connected road boundary direction and terminate
    where they meet the outer ring circle, avoiding diagonal artefacts.

    Args:
        center: Roundabout centre in world coordinates.
        arm: Normalised arm record from :func:`_normalize_roundabout_arm`.
        arm_idx: Arm index used in ``custom_tags``.
        outer_ring_radius: Outer radius of the ring road in metres.
        id_counter: Starting id counter.

    Returns:
        Tuple ``(roadlines, updated_id_counter)`` with up to 2 RoadLines.
    """
    in_point = np.asarray(arm.get("in_point", arm["point"]), dtype=float)
    out_point = np.asarray(arm.get("out_point", arm["point"]), dtype=float)
    h_in = float(arm.get("in_heading", arm["heading_inward"]))
    h_out = float(arm.get("out_heading", arm["heading_outward"]))

    incoming_lane_count = int(arm["incoming_lane_count"])
    outgoing_lane_count = int(arm["outgoing_lane_count"])
    lane_width = float(arm["lane_width"])

    in_normal = spatial.left_normal(h_in)
    out_normal = spatial.left_normal(h_out)

    incoming_outer_start = in_point - incoming_lane_count * lane_width * in_normal
    outgoing_outer_start = out_point - outgoing_lane_count * lane_width * out_normal

    incoming_outer_end = _ray_circle_intersection(
        start=incoming_outer_start,
        direction=spatial.heading_unit(h_in),
        center=center,
        radius=outer_ring_radius,
    )
    outgoing_outer_end = _ray_circle_intersection(
        start=outgoing_outer_start,
        direction=-spatial.heading_unit(h_out),
        center=center,
        radius=outer_ring_radius,
    )

    edge_specs = [
        ("incoming_outer_edge", np.vstack([incoming_outer_start, incoming_outer_end])),
        ("outgoing_outer_edge", np.vstack([outgoing_outer_start, outgoing_outer_end])),
    ]

    roadlines: list[RoadLine] = []

    for role, points in edge_specs:
        if np.linalg.norm(points[-1] - points[0]) < 1e-6:
            continue

        roadline = build_roadline_from_points(
            id_=id_counter,
            points=points,
            marking_kwargs=get_roadline_render_kwargs(
                roundabout_marking_token("ring_outer"),
                {
                    "module": "roundabout",
                    "role": "arm_outer_edge",
                    "edge_role": role,
                    "arm": arm_idx,
                    "render_width": 0.6,
                },
            ),
        )
        id_counter += 1
        roadlines.append(roadline)

    return roadlines, id_counter
