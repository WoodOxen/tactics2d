# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Socket-driven roundabout generator.

Roundabout generation follows the named-interface workflow:
1. The roundabout module owns the circular ring and separated entry/exit throats.
2. Each throat derives its yield-line angle from its own connection geometry.
3. Connector lane boundaries are kept virtual to avoid visual petal artefacts.
4. Short visible arm-edge roadlines close the seam with connected road modules.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from shapely.geometry import Polygon

from tactics2d.geometry import spatial
from tactics2d.map import DraftMap
from tactics2d.map.element import Area, Lane, RoadLine

from ..elements import build_pavement_junction
from ..interface import build_junction_interfaces
from ..junction_layout import normalize_arm_section, search_station_layouts
from .connector import (
    adaptive_connection_angle,
    build_bundle_lane_centerline,
    build_connector_centerline,
    build_connector_lane,
)
from .island import build_splitter_islands
from .ring import (
    arm_opening_half_angle,
    build_arm_outer_edge_roadlines,
    build_ring_openings,
    build_ring_sections,
    roundabout_junction_shape,
)

# The public arm interface preserves the approach-road alignment.  Applying a fixed
# angular deflection at this outer socket creates an artificial neck-in/S-bend
# before the splitter island.  Entry deflection belongs inside the connector.
_APPROACH_RADIAL_DEFLECTION = 0.0


def _build_connector_bundle(
    kind,
    arm,
    arm_idx,
    contact_offset,
    *,
    center,
    ring_radius,
    ring_lane_count,
    lane_width,
    speed_limit,
    step_size,
    id_counter,
):
    """Yield ring index, contact angle in radians, lane, roadlines and next ID in arm order."""
    entering = kind == "entry"
    lane_count = arm["incoming_lane_count" if entering else "outgoing_lane_count"]
    arm_point = arm["in_point" if entering else "out_point"]
    arm_heading = arm["in_heading" if entering else "out_heading"]
    arm_width = arm["lane_width"]
    arm_angle = arm["heading_outward"] % (2.0 * np.pi)
    contact_angle = arm_angle + contact_offset if entering else arm_angle - contact_offset

    # Narrow arms use the outermost ring lanes. Fit a shared reference between
    # carriageway centers, then offset it without pinching the bundle at the ring.
    first_ring_lane = ring_lane_count - lane_count
    lane_centers = np.arange(lane_count) + 0.5
    arm_points = arm_point - (lane_centers * arm_width)[:, None] * spatial.left_normal(arm_heading)
    radii = ring_radius + (first_ring_lane + lane_centers) * lane_width
    ring_points = center + radii[:, None] * spatial.heading_unit(contact_angle)
    arm_mean = np.mean(arm_points, axis=0)
    ring_mean = np.mean(ring_points, axis=0)
    circulating_heading = contact_angle + np.pi / 2.0
    turn = adaptive_connection_angle(
        kind, arm_mean, arm_heading, ring_mean, circulating_heading, step_size
    )
    if entering:
        start_heading, end_heading = arm_heading, circulating_heading + turn
        starts, ends = arm_points, ring_points
        start_mean, end_mean = arm_mean, ring_mean
    else:
        start_heading, end_heading = circulating_heading - turn, arm_heading
        starts, ends = ring_points, arm_points
        start_mean, end_mean = ring_mean, arm_mean
    reference = build_connector_centerline(
        kind, start_mean, start_heading, end_mean, end_heading, step_size
    )

    for lane_i, (start, end) in enumerate(zip(starts, ends)):
        ring_lane_i = first_ring_lane + lane_i
        bundle_offset = (0.5 * (lane_count - 1) - lane_i) * arm_width
        centerline = build_bundle_lane_centerline(reference, bundle_offset, start, end, kind)
        # Pin the road side to the socket and the opposite side to its actual
        # ring contact. Adjacent lanes may meet the ring at different angles.
        contact = centerline[-1 if entering else 0]
        dx, dy = contact - center
        angle = float(np.arctan2(dy, dx))
        radial = spatial.heading_unit(angle)
        ring_boundaries = (
            center + (ring_radius + ring_lane_i * lane_width) * radial,
            center + (ring_radius + (ring_lane_i + 1) * lane_width) * radial,
        )
        lane, markings, id_counter = build_connector_lane(
            kind,
            start if entering else contact,
            start_heading,
            contact if entering else end,
            end_heading,
            arm_width,
            arm["speed_limit"],
            speed_limit,
            arm_idx,
            lane_i,
            id_counter,
            centerline=centerline,
            start_boundary_points=None if entering else ring_boundaries,
            end_boundary_points=ring_boundaries if entering else None,
        )
        lane.custom_tags.update(
            {
                f"{kind}_angle_deg": float(np.rad2deg(turn)),
                "approach_radial_deflection_deg": float(np.rad2deg(_APPROACH_RADIAL_DEFLECTION)),
                "ring_lane_index": ring_lane_i,
                "bundle_offset_m": float(bundle_offset),
            }
        )
        unwrapped_angle = arm_angle + spatial.normalize_angle(angle - arm_angle)
        yield ring_lane_i, unwrapped_angle, lane, markings, id_counter


def _roundabout_build(
    center: np.ndarray,
    arms: list[dict[str, Any]],
    ring_radius: float,
    lane_width: float,
    speed_limit: float,
    step_size: float,
    island_type: str,
) -> DraftMap:
    """Build ring lanes, connector lanes, and interfaces for a roundabout.

    This function is the single implementation backing
    :class:`Roundabout`. It generates circulating ring-road segments
    between arm openings, Bezier entry/exit connector lanes for each arm,
    short seam-closure edge roadlines, and a circular junction pavement.

    Args:
        center: Roundabout centre in world coordinates.
        arms: At least two canonical directional arm sections.
        ring_radius: Inner edge radius of the ring road in metres.
        lane_width: Lane width in metres for both ring and arm connectors.
        speed_limit: Speed limit in km/h applied to ring and connector lanes.
        step_size: Arc sampling interval in metres.
        island_type: ``"solid"`` for a filled island or ``"hollow"`` for an
            annular island with an open centre.

    Returns:
        Draft with ``"arm_{i}_in"`` and ``"arm_{i}_out"`` interfaces for
        each arm index and a single junction element.

    Raises:
        ValueError: If fewer than 2 arms are provided.
    """
    center = np.asarray(center, dtype=float)

    if len(arms) < 2:
        raise ValueError("roundabout requires at least 2 arms.")

    # A normal roundabout carries as many circulating lanes as its widest
    # directional approach.  Narrower arms merge into the outermost subset;
    # they must not reduce the ring or attach to its innermost lane.
    normalized_arms = [
        normalize_arm_section(
            center=center, arm=arm, default_lane_width=lane_width, default_speed_limit=speed_limit
        )
        for arm in arms
    ]
    ring_lane_count = max(
        int(arm[key])
        for arm in normalized_arms
        for key in ("incoming_lane_count", "outgoing_lane_count")
    )
    outer_ring_radius = ring_radius + ring_lane_count * lane_width
    for arm in normalized_arms:
        # A real roundabout separates the two carriageways with a splitter
        # island and presents each one to the ring at an oblique angle.  The
        # interface point is the boundary next to that island, so shifting the two
        # interfaces in opposite tangential directions creates physical separation
        # without changing the public arm description.
        theta = float(arm["heading_outward"])
        tangent = spatial.left_normal(theta)
        splitter_half_width = max(1.25, 0.4 * float(arm["lane_width"]))
        deflection = _APPROACH_RADIAL_DEFLECTION
        base_point = np.asarray(arm["point"], dtype=float)
        arm["in_point"] = base_point + splitter_half_width * tangent
        arm["out_point"] = base_point - splitter_half_width * tangent
        arm["in_heading"] = theta + np.pi + deflection
        arm["out_heading"] = theta + deflection
        arm["splitter_half_width"] = splitter_half_width

    n_arms = len(normalized_arms)
    id_counter = 0

    lanes: list[Lane] = []
    roadlines: list[RoadLine] = []

    # Right-hand traffic circulates counter-clockwise so entries join the near
    # side of the ring without crossing circulating lanes.
    sorted_indices = sorted(
        range(n_arms), key=lambda idx: normalized_arms[idx]["heading_outward"] % (2.0 * np.pi)
    )

    base_opening_half_angles = [
        arm_opening_half_angle(arm, outer_ring_radius) for arm in normalized_arms
    ]
    opening_half_angles = [0.0] * n_arms
    for position, arm_idx in enumerate(sorted_indices):
        previous_idx = sorted_indices[(position - 1) % n_arms]
        next_idx = sorted_indices[(position + 1) % n_arms]
        angle = float(normalized_arms[arm_idx]["heading_outward"]) % (2.0 * np.pi)
        previous_angle = float(normalized_arms[previous_idx]["heading_outward"]) % (2.0 * np.pi)
        next_angle = float(normalized_arms[next_idx]["heading_outward"]) % (2.0 * np.pi)
        previous_gap = (angle - previous_angle) % (2.0 * np.pi)
        next_gap = (next_angle - angle) % (2.0 * np.pi)
        clearance_cap = 0.45 * min(previous_gap, next_gap)
        opening_half_angles[arm_idx] = min(base_opening_half_angles[arm_idx], clearance_cap)

    # Contacts close to the opening edges create useful approach deflection
    # and keep entry/exit curves local to their arm.
    contact_offsets = [0.9 * angle for angle in opening_half_angles]

    ring_lanes, ring_roadlines, ring_lanes_by_key, id_counter = build_ring_sections(
        center=center,
        arms=normalized_arms,
        sorted_arm_indices=sorted_indices,
        opening_half_angles=opening_half_angles,
        ring_radius=ring_radius,
        ring_lane_count=ring_lane_count,
        lane_width=lane_width,
        speed_limit=speed_limit,
        step_size=step_size,
        id_counter=id_counter,
    )
    lanes.extend(ring_lanes)
    roadlines.extend(ring_roadlines)

    entering_lane_ids: list[list[str]] = [[] for _ in range(n_arms)]
    exiting_lane_ids: list[list[str]] = [[] for _ in range(n_arms)]
    entry_lanes: dict[tuple[int, int], Lane] = {}
    exit_lanes: dict[tuple[int, int], Lane] = {}
    entry_contact_angles: dict[tuple[int, int], float] = {}
    exit_contact_angles: dict[tuple[int, int], float] = {}

    for arm_idx, arm in enumerate(normalized_arms):
        for kind, lane_ids, arm_lanes, angles in (
            ("entry", entering_lane_ids, entry_lanes, entry_contact_angles),
            ("exit", exiting_lane_ids, exit_lanes, exit_contact_angles),
        ):
            bundle = _build_connector_bundle(
                kind,
                arm,
                arm_idx,
                contact_offsets[arm_idx],
                center=center,
                ring_radius=ring_radius,
                ring_lane_count=ring_lane_count,
                lane_width=lane_width,
                speed_limit=speed_limit,
                step_size=step_size,
                id_counter=id_counter,
            )
            for ring_lane_i, angle, lane, markings, id_counter in bundle:
                lanes.append(lane)
                roadlines.extend(markings)
                lane_ids[arm_idx].append(lane.id_)
                arm_lanes[arm_idx, ring_lane_i] = lane
                angles[arm_idx, ring_lane_i] = angle

    opening_lanes, opening_roadlines, id_counter = build_ring_openings(
        center=center,
        arms=normalized_arms,
        sorted_arm_indices=sorted_indices,
        opening_half_angles=opening_half_angles,
        entry_offsets=contact_offsets,
        exit_offsets=contact_offsets,
        entry_contact_angles=entry_contact_angles,
        exit_contact_angles=exit_contact_angles,
        entry_lanes=entry_lanes,
        exit_lanes=exit_lanes,
        ring_lanes=ring_lanes_by_key,
        ring_radius=ring_radius,
        ring_lane_count=ring_lane_count,
        lane_width=lane_width,
        speed_limit=speed_limit,
        step_size=step_size,
        id_counter=id_counter,
    )
    lanes.extend(opening_lanes)
    roadlines.extend(opening_roadlines)

    for arm_idx, arm in enumerate(normalized_arms):
        edge_roadlines, id_counter = build_arm_outer_edge_roadlines(
            center=center,
            arm=arm,
            arm_idx=arm_idx,
            outer_ring_radius=outer_ring_radius,
            id_counter=id_counter,
        )
        roadlines.extend(edge_roadlines)

    island_shape = roundabout_junction_shape(center=center, radius=ring_radius, step_size=step_size)

    junction = build_pavement_junction(
        id_=id_counter,
        # The circulating lane polygons are the pavement.  A solid outer-disc
        # junction used to paint over them and made the roundabout look like a
        # black blob.  Keep the Junction for topology/export only.
        shape_points=[],
        center=center,
        junction_type="roundabout",
        custom_tags={
            "ring_radius": float(ring_radius),
            "outer_ring_radius": float(outer_ring_radius),
            "ring_lane_count": int(ring_lane_count),
        },
    )
    id_counter += 1
    island_holes = []
    if island_type == "hollow":
        hollow_radius = max(0.5, 0.65 * ring_radius)
        island_holes = [roundabout_junction_shape(center, hollow_radius, step_size)[:-1]]
    island = Area(
        id_=str(id_counter),
        geometry=Polygon(island_shape[:-1], holes=island_holes),
        subtype="traffic_island",
        color="#A8B5A2",
        inferred_participants=[],
        custom_tags={
            "module": "roundabout",
            "role": "central_island",
            "island_type": island_type,
            "ring_radius": float(ring_radius),
        },
    )
    id_counter += 1

    splitter_islands, id_counter = build_splitter_islands(
        center=center,
        arms=normalized_arms,
        outer_ring_radius=outer_ring_radius,
        id_counter=id_counter,
    )

    interfaces = build_junction_interfaces(
        normalized_arms=normalized_arms,
        entering_lane_ids=entering_lane_ids,
        exiting_lane_ids=exiting_lane_ids,
        module_name="roundabout",
        lanes=lanes,
    )

    return DraftMap.from_elements(
        lanes=lanes,
        roadlines=roadlines,
        junctions=[junction],
        areas=[island, *splitter_islands],
        interfaces=interfaces,
        next_id=id_counter,
    )


class Roundabout:
    """Roundabout generator with a circulating ring road.

    Each arm socket is placed on the circular outer boundary of the ring road.
    Connect ``Road`` or ``Road`` segments to the returned arm interfaces to
    produce curved approach roads.

    Attributes:
        ring_radius: Radius of the inner edge of the ring road in metres.
        ring_lane_count: Number of circulating lanes in the ring.
        lane_width: Lane width in metres (uniform for ring and arm stubs).
        speed_limit: Speed limit in km/h (applied to ring and arm stubs).
        step_size: Arc sampling interval in metres.
        island_type: Central-island geometry, ``"solid"`` or ``"hollow"``.
    """

    def __init__(
        self,
        ring_radius: float = 15.0,
        lane_width: float = 3.5,
        speed_limit: float = 20.0,
        step_size: float = 0.1,
        island_type: str = "solid",
    ) -> None:
        """Initialise the generator.

        Args:
            ring_radius: Radius of the inner edge of the ring road in metres.
            lane_width: Lane width in metres.
            speed_limit: Speed limit in km/h.
            step_size: Arc sampling interval in metres.
            island_type: ``"solid"`` for a filled island or ``"hollow"`` for
                an annular island with an open centre.

        Raises:
            ValueError: If ``lane_width <= 0``, ``ring_radius <= 0``, or
                ``step_size <= 0``.
        """
        if lane_width <= 0.0:
            raise ValueError("lane_width must be positive.")
        if ring_radius <= 0.0:
            raise ValueError("ring_radius must be positive.")
        if step_size <= 0.0:
            raise ValueError("step_size must be positive.")
        if island_type not in {"solid", "hollow"}:
            raise ValueError("island_type must be 'solid' or 'hollow'.")
        self.ring_radius = ring_radius
        self.lane_width = lane_width
        self.speed_limit = speed_limit
        self.step_size = step_size
        self.island_type = island_type

    def build(self, center: np.ndarray, arms: list[dict[str, Any]]) -> DraftMap:
        """Build a complete roundabout from directional arm sections.

        Args:
            center: 2-D world coordinate of the roundabout centre.
            arms: Canonical directional arm sections.

        Returns:
            Draft containing ring-road lanes, arm-stub lanes, roadlines, a
            junction polygon, and one named interface per arm
            keyed as ``"arm_{i}_in"`` and ``"arm_{i}_out"``.

        Raises:
            ValueError: If fewer than 2 arms are supplied, or any arm has
                invalid directional lane counts or lane width.
        """
        return _roundabout_build(
            center=center,
            arms=arms,
            ring_radius=self.ring_radius,
            lane_width=self.lane_width,
            speed_limit=self.speed_limit,
            step_size=self.step_size,
            island_type=self.island_type,
        )

    def build_on_references(self, *, center, references, arms, station_ranges):
        """Build a roundabout while jointly selecting reference stations."""
        return search_station_layouts(
            references,
            arms,
            station_ranges,
            lambda placed: self.build(center, placed),
            context="roundabout",
        )
