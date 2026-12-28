# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Place intersection interfaces on road references."""

from typing import Any

import numpy as np
from shapely.geometry import LineString

from tactics2d.geometry import spatial

from ...road_surface import sample_interface_frame
from ..junction_layout import build_arm_section, normalize_arm_section
from ..reference_curve import sample_constant_curvature


def try_build_intersection_on_references(
    builder, center, arms, references, minimum_radii, *, movements=None, previous_attempts=()
):
    """Build an intersection using synchronized stations on road references.

    Reference coordinates and arm lengths use metres. Headings use
    counterclockwise radians. The function does not modify the supplied
    references. It returns the first successful module and the evaluated
    layouts, or ``(None, attempts)`` when the available stations are
    insufficient. Pass previous_attempts from the same model, references,
    arms and movement plan when only the station budget changes. Failed
    stations are reused by exact position in metres.
    """
    if any(
        arm["incoming_lane_count"] != arm["outgoing_lane_count"] or arm["turn_pocket"]
        for arm in arms
    ):
        return None, []

    lines = []
    caps = []
    for arm, reference in zip(arms, references):
        points = np.asarray(reference)
        if np.linalg.norm(points[0] - center) > 1e-6:
            points = np.vstack([center, points])
        line = LineString(points)
        lines.append(line)
        available = arm["available_length_m"]
        cap = min(builder.socket_max_m, arm.get("socket_max_m", 0.35 * available))
        caps.append(cap * min(1.0, line.length / available))

    minimum = np.asarray(minimum_radii)
    caps = np.asarray(caps)
    if np.any(caps < minimum):
        return None, []

    failures = {tuple(a["stations_m"]): a["error"] for a in previous_attempts if not a["success"]}
    attempts = []
    for fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
        stations = (minimum + fraction * (caps - minimum)).tolist()
        attempt = dict(fractions=[fraction] * len(arms), stations_m=stations, mode="synchronized")
        attempts.append(attempt)
        key = tuple(stations)
        if key in failures:
            attempt.update(success=False, error=failures[key])
            continue
        placed = [
            build_arm_section(
                *sample_interface_frame(line, station),
                arm["incoming_lane_count"],
                arm["outgoing_lane_count"],
                builder.lane_width,
                arm["speed_limit"],
            )
            for arm, line, station in zip(arms, lines, stations)
        ]
        try:
            result = builder.build(center, placed, movements=movements)
        except ValueError as error:
            failures[key] = str(error)
            attempt.update(success=False, error=failures[key])
            continue
        attempt.update(
            success=True,
            points=[np.asarray(arm["outgoing_point"]).tolist() for arm in placed],
            headings_rad=[float(arm["outgoing_heading"]) for arm in placed],
        )
        return result, attempts
    return None, attempts


def build_arm_socket(
    center: np.ndarray, heading_outward: float, radius: float, curvature: float, step_size: float
) -> tuple[np.ndarray, float]:
    """Compute an intersection arm boundary point and its inward heading.

    Samples a short centerline segment from ``center`` outward, then reads
    the endpoint position and tangent to handle curved approaches.

    Args:
        center: Junction centre in world coordinates.
        heading_outward: Outward heading of the arm in radians.
        radius: Arm reach from the junction centre in metres.
        curvature: Signed approach curvature in m⁻¹.
        step_size: Sampling interval in metres.

    Returns:
        Tuple ``(boundary_point, inward_heading)`` where ``inward_heading``
        is the heading pointing from the boundary into the junction.
    """
    pts = sample_constant_curvature(center, heading_outward, radius, curvature, step_size)

    boundary_pt = pts[-1]
    tangent = pts[-1] - pts[-2]
    heading_out = float(np.arctan2(tangent[1], tangent[0]))

    return boundary_pt, heading_out + np.pi


def _place_arm_socket(center, arm, radius, step_size):
    """Update a radial arm at the requested radius in metres."""
    point, inward = build_arm_socket(
        center, arm["source_heading_outward"], radius, arm["curvature"], step_size
    )
    arm.update(point=point, radius=radius, heading_inward=inward, heading_outward=inward + np.pi)


def normalize_intersection_arm(
    center: np.ndarray, arm: dict[str, Any], default_lane_width: float, default_speed_limit: float
) -> dict[str, Any]:
    """Convert one canonical directional arm section for construction."""
    normalized = normalize_arm_section(center, arm, default_lane_width, default_speed_limit)
    normalized.update(
        available_length_m=arm.get("available_length_m"),
        socket_max_m=arm.get("socket_max_m"),
        fixed_socket=not arm.get("_radial_arm", False),
        source_heading_outward=normalized["heading_outward"],
    )
    return normalized


def arm_boundary_points(
    boundary_pt: np.ndarray,
    heading_inward: float,
    incoming_lane_count: int,
    outgoing_lane_count: int,
    lane_width: float,
) -> list[np.ndarray]:
    """Return the lateral boundary points across an intersection arm throat.

    Points are ordered from the outgoing-side outer edge to the incoming-side
    outer edge, with ``boundary_pt`` separating the two travel directions.

    Args:
        boundary_pt: Arm socket position in world coordinates.
        heading_inward: Heading pointing from the arm into the junction.
        incoming_lane_count: Number of lanes entering the junction.
        outgoing_lane_count: Number of lanes leaving the junction.
        lane_width: Width per lane in metres.

    Returns:
        List of ``incoming_lane_count + outgoing_lane_count + 1`` points spanning the arm
        throat width.
    """
    normal = spatial.left_normal(heading_inward)
    points = [boundary_pt + i * lane_width * normal for i in range(outgoing_lane_count, 0, -1)]
    points.append(boundary_pt)
    points.extend(boundary_pt - i * lane_width * normal for i in range(1, incoming_lane_count + 1))

    return points


def arm_lane_centers(
    boundary_pt: np.ndarray,
    heading_inward: float,
    incoming_lane_count: int,
    outgoing_lane_count: int,
    lane_width: float,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Return incoming and outgoing lane centre points at an arm throat.

    Incoming lanes carry traffic into the junction; outgoing lanes carry
    traffic out. Both sets are ordered from lane index 0 outward.

    Args:
        boundary_pt: Arm socket position in world coordinates.
        heading_inward: Heading pointing from the arm into the junction.
        incoming_lane_count: Number of lanes entering the junction.
        outgoing_lane_count: Number of lanes leaving the junction.
        lane_width: Width per lane in metres.

    Returns:
        Tuple ``(incoming_pts, outgoing_pts)`` with lengths ``incoming_lane_count``
        and ``outgoing_lane_count`` respectively.
    """
    normal = spatial.left_normal(heading_inward)

    incoming_pts = [
        boundary_pt - (i + 0.5) * lane_width * normal for i in range(incoming_lane_count)
    ]
    outgoing_pts = [
        boundary_pt + (i + 0.5) * lane_width * normal for i in range(outgoing_lane_count)
    ]

    return incoming_pts, outgoing_pts


def socket_radius_cap(arm, socket_max_m):
    """Respect a fixed socket, allocated cap, or standalone length limit."""
    if arm["fixed_socket"]:
        return float(arm["radius"])
    allocated = arm.get("socket_max_m")
    available = arm.get("available_length_m")
    if allocated is not None:
        return min(socket_max_m, float(allocated))
    return min(socket_max_m, 0.35 * float(available)) if available is not None else socket_max_m


def adapt_socket_radii(
    center: np.ndarray,
    arms: list[dict[str, Any]],
    acute_arm_deg: float,
    socket_max_m: float,
    step_size: float,
) -> None:
    """Expand acute arm sockets until adjacent carriageways have clearance."""
    order = sorted(range(len(arms)), key=lambda i: float(arms[i]["heading_outward"]))
    for pos, first_index in enumerate(order):
        second_index = order[(pos + 1) % len(order)]
        first, second = arms[first_index], arms[second_index]
        delta = abs(
            float(
                spatial.normalize_angle(
                    float(second["heading_outward"]) - float(first["heading_outward"])
                )
            )
        )
        delta = min(delta, 2 * np.pi - delta)
        if delta >= np.radians(acute_arm_deg):
            continue
        half_first = (
            0.5
            * (int(first["incoming_lane_count"]) + int(first["outgoing_lane_count"]))
            * float(first["lane_width"])
        )
        half_second = (
            0.5
            * (int(second["incoming_lane_count"]) + int(second["outgoing_lane_count"]))
            * float(second["lane_width"])
        )
        required = (half_first + half_second + 2.0) / max(2.0 * np.sin(delta / 2.0), 1e-6)
        for arm in (first, second):
            # A fixed interface need not lie on the radial ray of its heading.
            # Recomputing it at an unchanged radius still moves its position.
            if arm["fixed_socket"]:
                continue
            cap = socket_radius_cap(arm, socket_max_m)
            new_radius = min(cap, max(float(arm["radius"]), required))
            _place_arm_socket(center, arm, new_radius, step_size)


def reserve_corner_space(center, arms, socket_max_m, step_size):
    """Retreat sockets within available metre-valued bounds to fit curb fillets."""
    order = sorted(range(len(arms)), key=lambda index: arms[index]["heading_inward"])
    for _ in range(3):
        retreats = np.zeros(len(arms))
        for index, first in enumerate(order):
            second = order[(index + 1) % len(order)]
            a, b = arms[first], arms[second]
            h0, h3 = a["heading_inward"], b["heading_inward"] + np.pi
            u0, u3 = spatial.heading_unit(h0), spatial.heading_unit(h3)
            turn = float(spatial.normalize_angle(h3 - h0))
            matrix = np.column_stack([u0, u3])
            if abs(np.linalg.det(matrix)) < 1e-8 or turn >= 0:
                continue
            p0 = a["point"] - a["incoming_lane_count"] * a["lane_width"] * spatial.left_normal(h0)
            p3 = b["point"] + b["outgoing_lane_count"] * b["lane_width"] * spatial.left_normal(
                b["heading_inward"]
            )
            distances = np.linalg.solve(matrix, p3 - p0)
            desired = 1.5 * max(a["lane_width"], b["lane_width"]) * np.tan(abs(turn) / 2) + 0.5
            for arm_index, distance in zip((first, second), distances):
                retreats[arm_index] = max(retreats[arm_index], desired - distance)
        if not retreat_arm_sockets(center, arms, retreats, socket_max_m, step_size):
            break


def retreat_arm_sockets(center, arms, retreats, socket_max_m, step_size):
    """Retreat sockets within each arm's metre budget and report any movement."""
    changed = False
    for arm, retreat in zip(arms, retreats):
        radius = min(socket_radius_cap(arm, socket_max_m), arm["radius"] + retreat)
        if radius > arm["radius"] + 1e-6:
            _place_arm_socket(center, arm, radius, step_size)
            changed = True
    return changed
