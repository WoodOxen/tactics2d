# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Check shared episode limits for parking and racing."""

from shapely.geometry import Polygon

from tactics2d.traffic import ScenarioStatus, TrafficStatus


def check_scenario_limits(checks, agent_pose: Polygon) -> ScenarioStatus:
    """Advance the limit detectors once, stopping at the first event in priority order."""
    if checks["time_exceed"].update():
        return ScenarioStatus.TIME_EXCEEDED
    if checks["no_action"].update(agent_pose):
        return ScenarioStatus.NO_ACTION
    if checks["out_bound"].update(agent_pose):
        return ScenarioStatus.OUT_BOUND
    return ScenarioStatus.NORMAL


def episode_flags(
    scenario_status: ScenarioStatus, traffic_status: TrafficStatus
) -> tuple[bool, bool]:
    """Return Gymnasium termination and truncation flags for the checked step."""
    if scenario_status is ScenarioStatus.COMPLETED:
        return True, False
    return (
        False,
        scenario_status is not ScenarioStatus.NORMAL or traffic_status is not TrafficStatus.NORMAL,
    )
