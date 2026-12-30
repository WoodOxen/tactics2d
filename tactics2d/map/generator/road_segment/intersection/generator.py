# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Socket-driven generator for three- to six-arm intersections."""

from __future__ import annotations

from itertools import compress, repeat
from typing import Any

import numpy as np
from shapely import covers, prepare
from shapely.geometry import Polygon

from tactics2d.geometry import spatial
from tactics2d.map import DraftMap

from ..elements import (
    build_lane_with_virtual_boundaries,
    build_pavement_junction,
    build_roadline_from_points,
)
from ..interface import build_junction_interfaces
from ..junction_layout import search_station_layouts
from ..lane_geometry import lane_polygons
from .bundle import connector_bundle_geometries
from .connector_validation import MAX_OUTSIDE_AREA_M2
from .layout import (
    adapt_socket_radii,
    arm_boundary_points,
    arm_lane_centers,
    normalize_intersection_arm,
    reserve_corner_space,
    retreat_arm_sockets,
)
from .movement import classify_movement, pair_movement_lanes
from .surface import junction_boundary, movement_pavement


def _encloses(pavement, footprints):
    """Test uncovered area only for lanes crossing the road perimeter."""
    prepare(pavement)
    uncovered = compress(footprints, ~covers(pavement, footprints))
    return all(surface.difference(pavement).area <= MAX_OUTSIDE_AREA_M2 for surface in uncovered)


class Intersection:
    """Three- to six-arm intersection generator.

    Attributes:
        lane_width: Default lane width in metres for arm dicts that omit it.
        speed_limit: Default speed limit in km/h.
        step_size: Arc sampling interval in metres.
    """

    def __init__(
        self,
        lane_width: float = 3.5,
        speed_limit: float = 30.0,
        step_size: float = 0.1,
        connector_policy: str = "realistic",
        driving_side: str = "right",
        acute_arm_deg: float = 30.0,
        socket_max_m: float = 80.0,
        turn_radius_m: dict[str, float] | None = None,
        max_turn_angle_deg: float = 120.0,
    ) -> None:
        """Initialise the generator.

        Args:
            lane_width: Default lane width in metres.
            speed_limit: Default speed limit in km/h.
            step_size: Arc sampling interval in metres.

        Raises:
            ValueError: If ``step_size <= 0`` or ``lane_width <= 0``.
        """
        if lane_width <= 0.0:
            raise ValueError("lane_width must be positive.")
        if step_size <= 0.0:
            raise ValueError("step_size must be positive.")
        if connector_policy not in {"realistic", "connectivity"}:
            raise ValueError("connector_policy must be 'realistic' or 'connectivity'.")
        if driving_side not in {"right", "left"}:
            raise ValueError("driving_side must be 'right' or 'left'.")
        if not 0.0 < acute_arm_deg < 90.0:
            raise ValueError("acute_arm_deg must be in (0, 90).")
        if socket_max_m <= 0.0:
            raise ValueError("socket_max_m must be positive.")
        self.lane_width = lane_width
        self.speed_limit = speed_limit
        self.step_size = step_size
        self.connector_policy = connector_policy
        self.driving_side = driving_side
        self.acute_arm_deg = acute_arm_deg
        self.socket_max_m = socket_max_m
        self.turn_radius_m = dict(turn_radius_m or {"right": 8.0, "left": 12.0, "straight": 20.0})
        if set(self.turn_radius_m) != {"right", "left", "straight"} or any(
            value <= 0 for value in self.turn_radius_m.values()
        ):
            raise ValueError("turn_radius_m must contain positive right/left/straight values.")
        if not 90.0 <= max_turn_angle_deg <= 180.0:
            raise ValueError("max_turn_angle_deg must be in [90, 180].")
        self.max_turn_angle_deg = float(max_turn_angle_deg)

    def plan(self, arms: list[dict[str, Any]]) -> dict:
        """Plan default directed lane pairs for explicit arm sections."""
        return {key: tuple(move["pairs"]) for key, move in self.classified_movements(arms).items()}

    def classified_movements(self, arms: list[dict[str, Any]]) -> dict:
        """Return ordered arm pairs with their turn class and lane pairs.

        Arms supply lane counts and travel headings in counterclockwise radians.
        Slot indices run left to right in each direction of travel.
        """
        movements = {}
        for source, incoming in enumerate(arms):
            turns = {
                target: self.classify_movement(incoming, outgoing)
                for target, outgoing in enumerate(arms)
                if target != source
            }
            available = set(turns.values()) - {"uturn"}
            for target, turn in turns.items():
                if turn == "uturn":
                    continue
                pairs = pair_movement_lanes(
                    turn,
                    int(incoming["incoming_lane_count"]),
                    int(arms[target]["outgoing_lane_count"]),
                    available_turns=available,
                    lane_use=incoming.get("lane_use"),
                    policy=self.connector_policy,
                    driving_side=self.driving_side,
                )
                if pairs:
                    movements[source, target] = dict(turn=turn, pairs=pairs)
        return movements

    def classify_movement(self, incoming: dict[str, Any], outgoing: dict[str, Any]) -> str:
        """Classify one directed movement between canonical arm sections."""
        return classify_movement(
            float(incoming["incoming_heading"]),
            float(outgoing["outgoing_heading"]),
            self.max_turn_angle_deg,
        )

    def build_movement_geometries(
        self,
        incoming: dict[str, Any],
        outgoing: dict[str, Any],
        pairs: list[tuple[int, int]],
        *,
        pavement: Polygon,
        min_radius_m: float,
    ) -> dict:
        """Construct an explicitly authorized movement inside a common surface.

        Positions and radius use metres; arm headings follow vehicle travel.
        The caller supplies lane pairs derived from the original road topology.
        Return lane-index pairs mapped to (centerline, left, right) arrays. This
        creates no lane links and imposes no intermediate junction interface.
        Invalid surfaces, indices, or infeasible geometry raise ValueError.
        """
        if pavement.is_empty or not pavement.is_valid:
            raise ValueError(
                f"movement pavement is {pavement.geom_type}, "
                f"empty={pavement.is_empty}, valid={pavement.is_valid}"
            )
        if min_radius_m <= 0:
            raise ValueError(f"movement turn radius must be positive, got {min_radius_m}")
        if not pairs or any(
            not (
                0 <= i < int(incoming["incoming_lane_count"])
                and 0 <= j < int(outgoing["outgoing_lane_count"])
            )
            for i, j in pairs
        ):
            raise ValueError("movement requires nonempty valid lane-index pairs")
        if incoming["lane_width"] != outgoing["lane_width"]:
            raise ValueError("movement geometry requires equal endpoint lane widths")

        def centers(arm, side, entering, leaving):
            heading, width = float(arm["incoming_heading"]), float(arm["lane_width"])
            offset = 0.5 * (entering - leaving) * width
            divider = np.asarray(arm[side], dtype=float) + offset * spatial.left_normal(heading)
            return arm_lane_centers(divider, heading, entering, leaving, width)

        starts, _ = centers(incoming, "incoming_point", int(incoming["incoming_lane_count"]), 0)
        _, ends = centers(outgoing, "outgoing_point", 0, int(outgoing["outgoing_lane_count"]))
        geometries, _ = connector_bundle_geometries(
            pairs,
            starts,
            ends,
            float(incoming["incoming_heading"]),
            float(outgoing["outgoing_heading"]),
            float(incoming["lane_width"]),
            min_radius_m,
            self.step_size,
            pavement=movement_pavement(pavement),
        )
        return geometries

    def _fit_layout(self, center, arms, plan, pavement):
        """Fit all required turns before creating any map elements."""
        movable = [arm for arm in arms if not arm["fixed_socket"]]
        step = self.step_size
        if movable:
            adapt_socket_radii(center, arms, self.acute_arm_deg, self.socket_max_m, step)
            reserve_corner_space(center, arms, self.socket_max_m, step)

        for attempt, retreat in enumerate((2.0, 4.0, 8.0, 8.0, 8.0, 0.0), 1):
            sections = [
                (
                    arm["point"],
                    arm["heading_inward"],
                    arm["incoming_lane_count"],
                    arm["outgoing_lane_count"],
                    arm["lane_width"],
                )
                for arm in arms
            ]
            centers = [arm_lane_centers(*section) for section in sections]
            if pavement is None:
                edges = [arm_boundary_points(*section) for section in sections]
                widest = junction_boundary(arms, edges, step, 1e6)
                area = Polygon(widest[0])
                if not area.is_valid:
                    raise ValueError(
                        "junction curb polygon is invalid for the supplied arm geometry"
                    )
            else:
                area = pavement
            allowed = movement_pavement(area)
            prepare(allowed)

            # A layout is infeasible at its first failed bundle. All movable
            # sockets retreat together even if only one pair was obstructed.
            bundles = []
            try:
                for source, target, turn, pairs in plan:
                    incoming, outgoing = arms[source], arms[target]
                    geometry, metadata = connector_bundle_geometries(
                        pairs,
                        centers[source][0],
                        centers[target][1],
                        incoming["heading_inward"],
                        outgoing["heading_outward"],
                        min(incoming["lane_width"], outgoing["lane_width"]),
                        self.turn_radius_m[turn],
                        step,
                        pavement=allowed,
                    )
                    bundles.append((geometry, metadata))
            except ValueError as error:
                failure = error
            else:
                footprints = [
                    lane_polygons(left, right)
                    for geometry, _ in bundles
                    for _, left, right in geometry.values()
                ]
                if pavement is not None:
                    if not _encloses(allowed, footprints):
                        raise ValueError("shared pavement does not enclose connector lane surfaces")
                    return bundles, None, ()

                for scale in (1.0, 1.5, 2.0, 4.0):
                    boundary, corners = junction_boundary(arms, edges, step, scale)
                    candidate = Polygon(boundary)
                    if not candidate.is_valid:
                        break
                    if _encloses(movement_pavement(candidate), footprints):
                        return bundles, boundary, corners
                else:
                    if _encloses(allowed, footprints):
                        return bundles, *widest
                failure = ValueError("junction curb does not enclose connector lane surfaces")

            if not retreat_arm_sockets(center, movable, repeat(retreat), self.socket_max_m, step):
                break
        raise ValueError(
            f"junction layout cannot satisfy connector geometry after "
            f"{attempt} attempts: {failure}"
        ) from failure

    def build(
        self,
        center: np.ndarray,
        arms: list[dict[str, Any]],
        *,
        movements: dict | None = None,
        pavement: Polygon | None = None,
    ) -> DraftMap:
        """Build an intersection from canonical directional arm sections."""
        if not 3 <= len(arms) <= 6:
            raise ValueError("intersection requires between 3 and 6 arms.")
        center = np.asarray(center, dtype=float)
        sections = [
            normalize_intersection_arm(center, arm, self.lane_width, self.speed_limit)
            for arm in arms
        ]
        if movements is None:
            plan = [
                (a, b, m["turn"], m["pairs"])
                for (a, b), m in self.classified_movements(arms).items()
            ]
        else:
            plan = []
            for (a, b), slots in sorted(movements.items(), key=lambda item: item[0][0]):
                if not (0 <= a < len(arms) and 0 <= b < len(arms)) or a == b:
                    raise ValueError("movement must connect two distinct valid arms")
                turn = self.classify_movement(arms[a], arms[b])
                pairs = list(slots)
                if turn not in self.turn_radius_m or not pairs:
                    raise ValueError("movement requires a valid turn and nonempty lane pairs")
                if any(
                    not (
                        0 <= i < sections[a]["incoming_lane_count"]
                        and 0 <= j < sections[b]["outgoing_lane_count"]
                    )
                    for i, j in pairs
                ):
                    raise ValueError("movement lane index exceeds its arm lane count")
                plan.append((a, b, turn, pairs))

        if pavement is not None and (pavement.is_empty or not pavement.is_valid):
            raise ValueError("shared pavement must be a nonempty valid polygon")
        bundles, shape, corners = self._fit_layout(center, sections, plan, pavement)
        lanes, roadlines, junctions = [], [], []
        entering, exiting = [[] for _ in arms], [[] for _ in arms]
        counter = 0
        for (a, b, turn, pairs), (geometry, metadata) in zip(plan, bundles):
            speed = min(sections[a]["speed_limit"], sections[b]["speed_limit"], self.speed_limit)
            marking = dict(marking_token="intersection_connection", from_arm=a, to_arm=b, turn=turn)
            boundary_tags = (dict(marking, side="left"), dict(marking, side="right"))
            for i, j in pairs:
                path, left, right = geometry[i, j]
                lane, boundaries = build_lane_with_virtual_boundaries(
                    counter,
                    left,
                    right,
                    speed_limit=speed,
                    centerline=path,
                    boundary_tags=boundary_tags,
                    custom_tags=dict(
                        module="intersection",
                        from_arm=a,
                        to_arm=b,
                        incoming_lane_index=i,
                        outgoing_lane_index=j,
                        turn=turn,
                        min_turn_radius_m=float(self.turn_radius_m[turn]),
                        bundle_id=f"{a}:{b}:{turn}",
                        **metadata[i, j],
                    ),
                )
                counter += 3
                lanes.append(lane)
                roadlines.extend(boundaries)
                entering[a].append(lane.id_)
                exiting[b].append(lane.id_)

        for points, tags in corners:
            roadlines.append(
                build_roadline_from_points(
                    counter,
                    points,
                    type_="road_border",
                    subtype="solid",
                    color="white",
                    custom_tags={"module": "intersection", "role": "corner_boundary", **tags},
                )
            )
            counter += 1
        if shape is not None:
            junctions.append(
                build_pavement_junction(
                    id_=counter,
                    shape_points=list(map(tuple, shape.tolist())),
                    center=center,
                    junction_type="intersection",
                )
            )
            counter += 1
        interfaces = build_junction_interfaces(
            normalized_arms=sections,
            entering_lane_ids=entering,
            exiting_lane_ids=exiting,
            module_name="intersection",
            lanes=lanes,
        )
        return DraftMap.from_elements(
            lanes=lanes,
            roadlines=roadlines,
            junctions=junctions,
            interfaces=interfaces,
            next_id=counter,
        )

    def build_on_references(
        self, *, center, references, arms, station_ranges, movements=None, pavement=None
    ):
        """Build an intersection while jointly selecting reference stations."""
        return search_station_layouts(
            references,
            arms,
            station_ranges,
            lambda placed: self.build(center, placed, movements=movements, pavement=pavement),
            context="intersection",
        )
