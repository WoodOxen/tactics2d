# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Place junction arms on road references."""

from itertools import product

import numpy as np
from shapely.geometry import LineString

from tactics2d.geometry import spatial


def build_arm_section(
    point,
    outward_heading,
    incoming_lane_count,
    outgoing_lane_count,
    lane_width=3.5,
    speed_limit=50.0,
):
    """Create one canonical directional arm section from its divider point."""
    point = np.asarray(point, dtype=float)
    outward_heading = float(outward_heading)
    incoming_heading = outward_heading + np.pi
    normal = spatial.left_normal(incoming_heading)
    return {
        "incoming_point": point - 0.5 * incoming_lane_count * lane_width * normal,
        "incoming_heading": incoming_heading,
        "outgoing_point": point + 0.5 * outgoing_lane_count * lane_width * normal,
        "outgoing_heading": outward_heading,
        "incoming_lane_count": int(incoming_lane_count),
        "outgoing_lane_count": int(outgoing_lane_count),
        "lane_width": float(lane_width),
        "speed_limit": float(speed_limit),
    }


def reverse_arm_section(arm):
    """Return the same physical section with both travel directions swapped."""
    return {
        "incoming_point": np.asarray(arm["outgoing_point"], dtype=float),
        "incoming_heading": float(arm["outgoing_heading"]),
        "outgoing_point": np.asarray(arm["incoming_point"], dtype=float),
        "outgoing_heading": float(arm["incoming_heading"]),
        "incoming_lane_count": int(arm["outgoing_lane_count"]),
        "outgoing_lane_count": int(arm["incoming_lane_count"]),
        "lane_width": float(arm["lane_width"]),
        "speed_limit": float(arm["speed_limit"]),
    }


def normalize_arm_section(center, arm, default_lane_width, default_speed_limit):
    """Validate a canonical arm section and derive its divider pose."""
    required = {
        "incoming_point",
        "incoming_heading",
        "outgoing_point",
        "outgoing_heading",
        "incoming_lane_count",
        "outgoing_lane_count",
    }
    if not required.issubset(arm):
        raise ValueError(f"Arm section is missing fields: {sorted(required - set(arm))}")

    lane_width = float(arm.get("lane_width", default_lane_width))
    incoming_count = int(arm["incoming_lane_count"])
    outgoing_count = int(arm["outgoing_lane_count"])
    if incoming_count < 1 or outgoing_count < 1:
        raise ValueError("arm lane counts must be positive")
    if lane_width <= 0.0:
        raise ValueError("arm lane width must be positive")
    incoming_heading = float(arm["incoming_heading"])
    outgoing_heading = float(arm["outgoing_heading"])
    if abs(spatial.normalize_angle(incoming_heading - outgoing_heading - np.pi)) > np.deg2rad(5.0):
        raise ValueError("incoming and outgoing arm headings must face opposite directions")

    normal = spatial.left_normal(incoming_heading)
    incoming_divider = np.asarray(arm["incoming_point"], dtype=float) + (
        0.5 * incoming_count * lane_width * normal
    )
    outgoing_divider = np.asarray(arm["outgoing_point"], dtype=float) - (
        0.5 * outgoing_count * lane_width * normal
    )
    if np.linalg.norm(incoming_divider - outgoing_divider) > 0.25:
        raise ValueError("incoming and outgoing arm sections do not share one divider")
    point = 0.5 * (incoming_divider + outgoing_divider)
    return {
        "point": point,
        "heading_outward": outgoing_heading,
        "heading_inward": incoming_heading,
        "incoming_lane_count": incoming_count,
        "outgoing_lane_count": outgoing_count,
        "lane_width": lane_width,
        "speed_limit": float(arm.get("speed_limit", default_speed_limit)),
        "curvature": 0.0,
        "radius": float(np.linalg.norm(point - np.asarray(center, dtype=float))),
    }


def place_radial_arms(
    center, arms, *, default_radius=8.0, default_lane_width=3.5, default_speed_limit=50.0
):
    """Place directional arm requests around a junction center."""
    center = np.asarray(center, dtype=float)
    placed = []
    for arm in arms:
        heading = float(arm["heading"])
        radius = float(arm.get("radius", default_radius))
        section = build_arm_section(
            center + radius * np.array([np.cos(heading), np.sin(heading)]),
            heading,
            arm["incoming_lane_count"],
            arm["outgoing_lane_count"],
            arm.get("lane_width", default_lane_width),
            arm.get("speed_limit", default_speed_limit),
        )
        section.update(
            lane_use=arm.get("lane_use"),
            available_length_m=arm.get("available_length_m"),
            socket_max_m=arm.get("socket_max_m"),
            _radial_arm=True,
        )
        placed.append(section)
    return placed


def _joint_station_fractions(count):
    values = (0.5, 0.25, 0.75, 0.0, 1.0)
    return sorted(
        product(values, repeat=count), key=lambda row: (sum(abs(value - 0.5) for value in row), row)
    )


def _section_arm(line, station, arm):
    point = np.asarray(line.interpolate(float(station)).coords[0])
    before = np.asarray(line.interpolate(max(0.0, station - 0.125)).coords[0])
    after = np.asarray(line.interpolate(min(line.length, station + 0.125)).coords[0])
    outward = float(np.arctan2(*(after - before)[::-1]))
    inward = outward + np.pi
    width = float(arm.get("lane_width", 3.5))
    incoming = int(arm["incoming_lane_count"])
    outgoing = int(arm["outgoing_lane_count"])
    normal = spatial.left_normal(inward)
    return {
        **arm,
        "incoming_point": point - 0.5 * incoming * width * normal,
        "incoming_heading": inward,
        "outgoing_point": point + 0.5 * outgoing * width * normal,
        "outgoing_heading": outward,
    }


def _iter_reference_station_layouts(references, arms, station_ranges):
    """Yield joint station choices and their canonical arm sections."""
    lines = [
        reference if isinstance(reference, LineString) else LineString(reference)
        for reference in references
    ]
    ranges = np.asarray(station_ranges, dtype=float)
    if (
        ranges.shape != (len(lines), 2)
        or np.any(ranges[:, 0] < 0.0)
        or np.any(ranges[:, 0] > ranges[:, 1])
    ):
        raise ValueError("station_ranges must have ordered (minimum, maximum) rows")
    if any(maximum > line.length for line, (_, maximum) in zip(lines, ranges)):
        raise ValueError("station range exceeds its reference length")

    for fraction in _joint_station_fractions(len(lines)):
        stations = ranges[:, 0] + np.asarray(fraction) * (ranges[:, 1] - ranges[:, 0])
        placed = [
            _section_arm(line, station, arm) for line, station, arm in zip(lines, stations, arms)
        ]
        yield stations, placed


def search_station_layouts(references, arms, station_ranges, build_candidate, *, context):
    """Build the first feasible joint arm layout along road references."""
    attempt_count = 0
    last_attempt = None
    for stations, placed in _iter_reference_station_layouts(references, arms, station_ranges):
        attempt_count += 1
        try:
            draft = build_candidate(placed)
        except (RuntimeError, ValueError) as error:
            last_attempt = {"stations_m": stations.tolist(), "error": str(error)}
            continue
        return draft, {index: float(station) for index, station in enumerate(stations)}
    raise RuntimeError(
        f"{context} station search exhausted {attempt_count} candidates: {last_attempt}"
    )
