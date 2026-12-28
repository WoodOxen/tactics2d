# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Plan intersection movements and lane pairs."""

from __future__ import annotations

import numpy as np

from tactics2d.geometry import spatial


def classify_movement(
    inc_heading: float, out_heading: float, max_turn_angle_deg: float = 120.0
) -> str:
    """Classify a connection as a right turn, straight, or left turn.

    ``inc_heading`` is the direction a vehicle travels *into* the junction;
    ``out_heading`` is the direction it travels *out*.  Going straight keeps
    the same travel direction, so the two headings are equal (a through road
    carries traffic toward the junction on one side and away on the opposite
    side, both pointing the same way).  A 90° change to the driver's right is
    ``"right"``, to the left is ``"left"``.

    Args:
        inc_heading: Inward heading of the incoming arm in radians.
        out_heading: Outward heading of the outgoing arm in radians.

    Returns:
        ``"right"``, ``"straight"``, or ``"left"``.
    """
    # ``inc_heading`` already points in the vehicle's travel direction into
    # the junction.  The opposite arm's outward heading points in that same
    # direction for a straight movement, so no 180-degree flip is needed.
    angle = spatial.normalize_angle(out_heading - inc_heading)

    # Movements beyond the configured angle are hairpin/U-turn equivalents between
    # near-parallel arms, not ordinary left/right turns.
    # Sampling world-coordinate tangents introduces roundoff at exact angular
    # thresholds; classification must not change when a map is translated.
    angular_tolerance = 1e-9
    if abs(angle) > np.radians(max_turn_angle_deg) + angular_tolerance:
        return "uturn"
    if angle > np.pi / 4.0 + angular_tolerance:
        return "left"
    if angle < -np.pi / 4.0 - angular_tolerance:
        return "right"

    return "straight"


def pair_movement_lanes(
    turn: str,
    incoming_lane_count: int,
    outgoing_lane_count: int,
    *,
    available_turns: set[str] | None = None,
    lane_use: dict | None = None,
    policy: str = "realistic",
    driving_side: str = "right",
) -> list[tuple[int, int]]:
    """Return ``(incoming_lane_idx, outgoing_lane_idx)`` pairs for a turn type.

    Slots run left to right in each lane's direction of travel. A left turn
    arrives in the leftmost target slot, and a right turn in the rightmost.
    Straight movements pair eligible slots in physical order.

    Args:
        turn: Direction of travel through the intersection.
        incoming_lane_count: Number of lanes in the incoming arm.
        outgoing_lane_count: Number of lanes in the outgoing arm.
        available_turns: Directions served by this approach. If omitted,
            realistic approaches with at least three lanes reserve both end slots.
        lane_use: Allowed directions keyed by physical incoming slot.
        policy: Lane allocation policy, realistic or connectivity.
        driving_side: Traffic side, which determines the near-side turn.
    """
    if incoming_lane_count <= 0 or outgoing_lane_count <= 0:
        return []

    last = incoming_lane_count - 1
    turn_slot = 0 if turn == "left" else last
    if lane_use:
        source_indices = [
            index
            for index in range(incoming_lane_count)
            if turn in lane_use.get(index, lane_use.get(str(index), ()))
        ]
    elif policy == "connectivity":
        source_indices = [turn_slot] if turn == driving_side else range(incoming_lane_count)
    elif available_turns and "straight" not in available_turns and incoming_lane_count > 1:
        if len(available_turns) == 1:
            source_indices = range(incoming_lane_count)
        elif turn == driving_side:
            source_indices = [turn_slot]
        else:
            source_indices = (
                range(last) if driving_side == "right" else range(1, incoming_lane_count)
            )
    elif turn == "straight":
        if incoming_lane_count <= 2:
            source_indices = range(incoming_lane_count)
        else:
            turns = {"left", "right"} if available_turns is None else available_turns
            source_indices = range(
                int("left" in turns), incoming_lane_count - int("right" in turns)
            )
    else:
        source_indices = [turn_slot]

    if turn == "straight":
        target_indices = range(outgoing_lane_count)
    else:
        target_indices = [0 if turn == "left" else outgoing_lane_count - 1]
    if not source_indices or not target_indices:
        return []
    pair_count = max(len(source_indices), len(target_indices))
    return [
        (
            source_indices[i * len(source_indices) // pair_count],
            target_indices[i * len(target_indices) // pair_count],
        )
        for i in range(pair_count)
    ]
