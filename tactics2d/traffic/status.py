# Copyright (C) 2024, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Scenario progress and traffic status codes."""


from enum import IntEnum


class ScenarioStatus(IntEnum):
    """Progress and termination states for a traffic scenario.

    | Status | Meaning |
    |---|---|
    | `NORMAL` | The scenario is running. |
    | `COMPLETED` | The scenario reached its goal. |
    | `TIME_EXCEEDED` | The time limit expired before completion. |
    | `OUT_BOUND` | The ego vehicle left the map. |
    | `NO_ACTION` | The ego vehicle remained idle for the specified interval. |
    | `FAILED` | The scenario failed. See [TrafficStatus][tactics2d.traffic.TrafficStatus] or a custom status for the cause. |
    """

    NORMAL = 1
    COMPLETED = 2
    TIME_EXCEEDED = 3
    OUT_BOUND = 4
    NO_ACTION = 5
    FAILED = 6


class TrafficStatus(IntEnum):
    """Traffic conditions and violations for the ego vehicle.

    | Status | Meaning |
    |---|---|
    | `NORMAL` | The vehicle is operating normally. |
    | `UNKNOWN` | The traffic status has not been determined. |
    | `COLLISION_STATIC` | The vehicle collides with a static object. |
    | `COLLISION_DYNAMIC` | The vehicle collides with another participant. |
    | `OFF_ROUTE` | The vehicle has left its planned route. |
    | `OFF_LANE` | The vehicle has left its lane. |
    | `VIOLATION_RETROGRADE` | The vehicle travels against the lane direction. |
    | `VIOLATION_NON_DRIVABLE` | The vehicle enters a prohibited area such as a sidewalk or traffic island. |
    | `VIOLATION_TRAFFIC_LIGHT` | The vehicle disobeys a traffic light. |
    | `VIOLATION_TRAFFIC_SIGN` | The vehicle disobeys a traffic sign. |
    """

    NORMAL = 1
    UNKNOWN = 2
    COLLISION_STATIC = 3
    COLLISION_DYNAMIC = 4
    OFF_ROUTE = 5
    OFF_LANE = 6
    VIOLATION_RETROGRADE = 7
    VIOLATION_NON_DRIVABLE = 8
    VIOLATION_TRAFFIC_LIGHT = 9
    VIOLATION_TRAFFIC_SIGN = 10
