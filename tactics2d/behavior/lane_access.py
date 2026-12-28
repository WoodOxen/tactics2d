# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Map controlled vehicles to routing participants."""

from __future__ import annotations

from shapely.geometry import Point, Polygon

from tactics2d.map.element import Map
from tactics2d.participant.element import ParticipantBase, Vehicle


def routing_participant(participant: ParticipantBase) -> str | None:
    """Return the vehicle's access class, leaving non-vehicle observations unrestricted."""
    if not isinstance(participant, Vehicle):
        return None
    vehicle_type = (participant.type_ or "").lower()
    return vehicle_type if vehicle_type in {"bus", "emergency"} else "car"


def initial_lane_candidates(
    map_: Map, position: tuple[float, float], allowed: set[str | int]
) -> set[str | int]:
    """Keep an observed vehicle on its lane when the map identifies it.

    A nearby legal lane cannot justify moving an observation across a boundary.
    Use ordinary radius matching in gaps and on maps with only centerlines.
    """
    point = Point(position)
    occupied = {
        lane_id
        for lane_id in map_.query_point(position)
        if lane_id in map_.lanes and Polygon(map_.lanes[lane_id].geometry).covers(point)
    }
    return allowed & occupied if occupied else allowed
