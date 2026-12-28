# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Scene construction and reference paths."""

from bisect import bisect_right
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional

import numpy as np

from tactics2d.geometry import spatial
from tactics2d.map.element import Map
from tactics2d.map.query import SemanticMapQuery
from tactics2d.participant.element import Vehicle

from ..lane_access import initial_lane_candidates, routing_participant
from .config import InterSimConfig
from .planner import ArcPath, lane_chain_points, match_lane, straight_path

# Adapted from InterSim (github.com/Tsinghua-MARS-Lab/InterSim), MIT,
# Copyright (c) 2022 Tsinghua MARS Lab.


@dataclass
class AgentRecord:
    """Per-agent state plus its forward reference path."""

    agent_id: object
    is_vehicle: bool
    length: float
    width: float
    x: float
    y: float
    heading: float
    v0: float
    path: Optional[ArcPath] = None
    s0: float = 0.0
    goal: Optional[np.ndarray] = None
    speed_limit: Optional[float] = None
    intent_speed: Optional[float] = None
    lane_id: Optional[object] = None
    route_poses: Optional[np.ndarray] = None
    # Braking/acceleration limits taken from the participant.
    max_accel: float = 3.0
    max_decel: float = 10.0
    routing_participant: Optional[str] = None
    # Maximum forward travel in metres before a blocked exit.
    stop_distance: Optional[float] = None

    @classmethod
    def from_participant(
        cls, config: InterSimConfig, participant, frame: int, state=None
    ) -> Optional["AgentRecord"]:
        """Build one agent record from its participant at ``frame``."""

        if participant is None:
            return None
        state = state if state is not None else current_state(participant, frame)
        if state is None:
            return None
        is_vehicle = isinstance(participant, Vehicle)
        length = participant.length
        width = participant.width
        if length is None or length <= 0.0:
            length = config.default_vehicle_length if is_vehicle else 0.6
        if width is None or width <= 0.0:
            width = config.default_vehicle_width if is_vehicle else 0.5
        speed = state.speed
        if speed is None:
            if state.vx is not None and state.vy is not None:
                speed = float(np.hypot(state.vx, state.vy))
            else:
                speed = 0.0
        goal_xy = getattr(participant, "goal_xy", None)
        goal = None
        if goal_xy is not None:
            goal_array = np.asarray(goal_xy, dtype=float)
            if goal_array.shape == (2,):
                goal = goal_array
        route_poses = getattr(participant, "route_poses", None)
        if route_poses is not None:
            route_poses = np.asarray(route_poses, dtype=float).reshape(-1, 3)
        return cls(
            agent_id=participant.id_,
            is_vehicle=is_vehicle,
            length=float(length),
            width=float(width),
            x=float(state.x),
            y=float(state.y),
            heading=spatial.normalize_angle(float(state.heading)),
            v0=float(max(0.0, speed)),
            routing_participant=(
                routing_participant(participant) if config.respect_lane_access else None
            ),
            goal=goal,
            route_poses=route_poses,
            intent_speed=float(getattr(participant, "intent_speed", 0.0) or 0.0),
            max_accel=float(getattr(participant, "max_accel", 0.0) or 3.0),
            max_decel=float(
                config.vehicle_decel_limit or getattr(participant, "max_decel", 0.0) or 10.0
            ),
        )

    def build_reference_path(
        self, config: InterSimConfig, map_: Optional[Map], *, candidate_lane_ids=None
    ) -> float:
        """Build the lane-following path (or a straight fallback) in place.

        Args:
            config (InterSimConfig): The model configuration.
            map_ (Optional[Map]): The map. None falls back to a straight path.
            candidate_lane_ids: Passable lanes shared by vehicles of the same class.

        Returns:
            The agent's arc-length offset on the path.
        """

        horizon = config.horizon_steps * config.dt
        lookahead = self.v0 * horizon + self.length + config.stop_margin + 10.0
        path = None
        s0 = 0.0
        if map_ is not None:
            if self.routing_participant is not None and candidate_lane_ids is None:
                candidate_lane_ids = SemanticMapQuery(map_).passable_lane_ids(
                    self.routing_participant
                )
            pose = (
                self.x,
                self.y,
                self.heading,
                config.lane_match_radius,
                config.lane_heading_tolerance_deg,
            )
            initial = candidate_lane_ids
            if initial is not None:
                initial = initial_lane_candidates(map_, (self.x, self.y), initial)
            matched = match_lane(map_, *pose, candidate_lane_ids=initial)
            if matched is None and candidate_lane_ids is not None:
                if match_lane(map_, *pose) is not None:
                    # Only prohibited lanes match. Keep the observed pose.
                    self.stop_distance = 0.0
                    return 0.0
            if matched is not None:
                lane_id, s0 = matched
                lane = map_.lanes[lane_id]
                self.lane_id = lane_id
                self.speed_limit = lane.speed_limit
                if self.routing_participant is not None:
                    # Include acceleration so that the lookahead extends past
                    # every position reachable during this planning horizon.
                    lookahead += 0.5 * min(self.max_accel, config.cruise_accel) * horizon**2
                chain = self._lane_points(config, map_, lane_id, lookahead, candidate_lane_ids)
                if chain is not None:
                    path = ArcPath(chain)
                    remaining = path.total_length - s0
                    if self.routing_participant is not None and remaining < lookahead:
                        self.stop_distance = max(
                            0.0, remaining - self.length / 2 - config.stop_margin
                        )
        if path is None:
            path = straight_path(self.x, self.y, self.heading, max(lookahead, 20.0))
            s0 = 0.0
        self.path = path
        return s0

    def _lane_points(
        self, config: InterSimConfig, map_: Map, lane_id: object, lookahead, candidate_lane_ids
    ) -> Optional[np.ndarray]:
        """Build the released rerouter's future-pose-guided lane sequence."""

        route = [lane_id]
        hints = self.route_poses if self.route_poses is not None else ()
        for x, y, heading in hints:
            matched = match_lane(
                map_,
                float(x),
                float(y),
                float(heading),
                5.0,
                config.lane_heading_tolerance_deg,
                candidate_lane_ids=candidate_lane_ids,
            )
            if matched is not None and matched[0] not in route:
                route.append(matched[0])
        if self.routing_participant is not None or len(route) == 1:
            return lane_chain_points(
                map_,
                lane_id,
                lookahead,
                goal=self.goal,
                participant=self.routing_participant,
                route_lane_ids=route if len(route) > 1 else (),
            )
        segments = []
        for route_lane_id in route:
            if route_lane_id not in map_.lanes:
                continue
            centerline = map_.lanes[route_lane_id].centerline()
            if centerline is None or len(centerline.coords) < 2:
                continue
            segments.append(np.asarray(centerline.coords, dtype=float))
        return np.concatenate(segments, axis=0) if segments else None


def build_scene_records(
    config: InterSimConfig,
    participants: Dict[object, object],
    frame: int,
    agent_ids: Optional[Iterable[object]] = None,
) -> Dict[object, AgentRecord]:
    """Collect the requested vehicles plus every agent near them.

    Args:
        config (InterSimConfig): The model configuration.
        participants (Dict): All participants in the scenario.
        frame (int): The current frame number. The unit is millisecond (ms).
        agent_ids (Iterable, optional): The agents to plan; all vehicles when
            None. Defaults to None.

    Returns:
        The scene records keyed by agent id.
    """

    requested_ids = _select_vehicle_ids(participants, agent_ids)
    records: Dict[object, AgentRecord] = {}
    for agent_id in requested_ids:
        record = AgentRecord.from_participant(config, participants.get(agent_id), frame)
        if record is not None:
            records[agent_id] = record

    requested_positions = np.asarray(
        [(record.x, record.y) for record in records.values()], dtype=float
    ).reshape(-1, 2)
    candidate_ids = []
    candidate_states = []
    for participant_id, participant in participants.items():
        if participant_id in records:
            continue
        state = current_state(participant, frame)
        if state is None:
            continue
        candidate_ids.append(participant_id)
        candidate_states.append(state)

    if not len(requested_positions) or not candidate_states:
        return records

    candidate_positions = np.asarray(
        [(state.x, state.y) for state in candidate_states], dtype=float
    )
    offsets = candidate_positions[:, None, :] - requested_positions[None, :, :]
    nearby = np.any(
        np.hypot(offsets[..., 0], offsets[..., 1]) <= config.interaction_distance, axis=1
    )
    for participant_id, state, is_nearby in zip(candidate_ids, candidate_states, nearby):
        if not is_nearby:
            continue
        participant = participants[participant_id]
        record = AgentRecord.from_participant(config, participant, frame, state=state)
        if record is not None:
            records[participant_id] = record
    return records


def _select_vehicle_ids(participants, agent_ids) -> List[object]:
    """Return the requested ids that are vehicles (all of them when None)."""

    if agent_ids is None:
        return [
            agent_id
            for agent_id, participant in participants.items()
            if isinstance(participant, Vehicle)
        ]
    selected = []
    for agent_id in agent_ids:
        participant = participants.get(agent_id)
        if participant is not None and isinstance(participant, Vehicle):
            selected.append(agent_id)
    return selected


def current_state(participant, frame: int):
    """Return the participant's latest state at or before ``frame``."""

    trajectory = participant.trajectory
    index = bisect_right(trajectory.frames, frame) - 1
    if index < 0:
        return None
    return trajectory.get_state(trajectory.frames[index])
