# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Lane-following trajectory rollout for LimSim-style actions."""

from typing import List, Optional, Tuple

import numpy as np
from shapely.geometry import LineString, Point

from tactics2d.geometry import polyline, spatial
from tactics2d.map.element import Map
from tactics2d.map.query import SemanticMapQuery

from .action import LimSimAction
from .config import LimSimConfig
from .decision_state import AgentDecisionState


def route_for_agent(agent: AgentDecisionState, map_: Map, config: LimSimConfig) -> tuple:
    """Choose a continuous route for both the follower and Frenet planner."""

    query = SemanticMapQuery(map_)
    user = agent.routing_participant
    if not query.can_pass(agent.lane_id, user):
        return ()
    preferred = agent.route_lane_ids
    route = [agent.lane_id]
    if len(preferred) > 1 and agent.lane_id in preferred:
        start = preferred.index(agent.lane_id)
        prefix = preferred[start : start + config.max_routes_per_agent]
        if user is None:
            return tuple(prefix)
        route = query.get_passable_route(agent.lane_id, prefix, user)

    while len(route) < config.max_routes_per_agent:
        candidates = query.get_passable_successors(route[-1], user)
        if not candidates:
            break
        next_lane = min(candidates, key=lambda lane: (lane not in preferred, lane))
        if next_lane in route:
            break
        route.append(next_lane)
    return tuple(route)


def lane_change_target(agent: AgentDecisionState, action: LimSimAction, map_: Optional[Map]):
    """Return the closest permitted neighbor at the current lane-local position."""

    if not action.is_lane_change or map_ is None or agent.lane_id not in map_.lanes:
        return None
    direction = "left" if action == LimSimAction.LCL else "right"
    s = agent.route_progress
    if agent.routing_participant is not None:
        projection = map_.lanes[agent.lane_id].project_point(agent.location)
        if projection is not None:
            s = projection.s
    candidates = SemanticMapQuery(map_).get_passable_neighbors(
        agent.lane_id, direction, agent.routing_participant, s=s
    )
    return map_.find_nearest_lane(agent.location, candidate_lane_ids=sorted(candidates))


def route_end(agent: AgentDecisionState, map_: Map, lane_ids, path, start_s: float) -> float:
    """Keep the front bumper on the legal route when there is no usable exit."""

    if (
        agent.routing_participant is not None
        and lane_ids
        and not SemanticMapQuery(map_).get_passable_successors(
            lane_ids[-1], agent.routing_participant
        )
    ):
        return max(start_s, path.length - agent.length / 2.0)
    return path.length


class LaneFollower:
    """Roll out actions along lane centerlines when possible."""

    def __init__(self, config: LimSimConfig):
        self.config = config
        self._route_path_cache = {}
        self._centerline_cache = {}
        self._lane_width_cache = {}

    def rollout(
        self,
        agent: AgentDecisionState,
        action: LimSimAction,
        map_: Optional[Map],
        steps: Optional[int] = None,
    ) -> List[AgentDecisionState]:
        """Generate future states for one agent under one high-level action."""

        horizon = self.config.horizon_steps if steps is None else steps
        return list(self._iter_states(agent, action, map_, horizon))

    def advance_endpoint(
        self, agent: AgentDecisionState, action: LimSimAction, map_: Optional[Map], steps: int
    ) -> AgentDecisionState:
        """Advance ``steps`` simulation ticks without retaining intermediate states."""

        if steps <= 0:
            return agent.with_updates(action=action)
        for current in self._iter_states(agent, action, map_, steps):
            pass
        return current

    def _iter_states(
        self, agent: AgentDecisionState, action: LimSimAction, map_: Optional[Map], horizon: int
    ):
        """Yield the exact states used by both dense rollout and coarse search."""

        restricted = self.config.respect_lane_access and map_ is not None
        agent = agent.with_lane_access(restricted)
        target = lane_change_target(agent, action, map_) if restricted else None
        if restricted and action.is_lane_change and target is None:
            action = LimSimAction.KS
        route_path, route_lanes, progress, end = self._select_route(agent, map_)
        speed = agent.speed
        current = agent
        for _ in range(horizon):
            accel = 0.0
            if action == LimSimAction.AC:
                accel = self.config.acceleration
            elif action == LimSimAction.DC:
                accel = self.config.deceleration
            speed = float(
                np.clip(
                    speed + accel * self.config.dt, self.config.min_speed, self.config.max_speed
                )
            )
            transition = self._lane_transition(current, action, map_) if not restricted else None
            if transition is not None:
                current = transition
                route_path, route_lanes, progress, end = self._select_route(current, map_)

            if route_path is not None and route_path.length > 1e-6:
                if end < route_path.length:
                    speed = min(
                        speed, np.sqrt(2 * self.config.frenet_stop_deceleration * (end - progress))
                    )
                progress = min(progress + speed * self.config.dt, end)
                if restricted and progress >= end:
                    speed = 0.0
                point = route_path.interpolate(progress)
                lookahead = route_path.interpolate(min(progress + 0.5, route_path.length))
                # At the end of the route the lookahead collapses onto the vehicle and
                # carries no direction; hold the last heading instead of spinning to zero.
                heading = current.heading
                if lookahead.distance(point) > 1e-6:
                    heading = spatial.normalize_angle(
                        np.arctan2(lookahead.y - point.y, lookahead.x - point.x)
                    )
                lane_id = current.lane_id
                if restricted and len(route_lanes) > 1:
                    lane_id = map_.find_nearest_lane(
                        point.coords[0], candidate_lane_ids=route_lanes
                    )
                if restricted and action.is_lane_change and lane_id != target:
                    projected = current.with_updates(lane_id=lane_id, x=point.x, y=point.y)
                    if lane_change_target(projected, action, map_) != target:
                        action = LimSimAction.KS
                lateral_offset = self._next_lateral_offset(current, action)
                if restricted and action.is_lane_change and lane_id == target:
                    # Complete one change without drifting through the target lane.
                    lateral_offset = np.sign(current.lateral_offset) * max(
                        abs(current.lateral_offset) - self.config.lateral_speed * self.config.dt,
                        0.0,
                    )
                x = float(point.x - lateral_offset * np.sin(heading))
                y = float(point.y + lateral_offset * np.cos(heading))
                current = current.with_updates(
                    x=x,
                    y=y,
                    heading=heading,
                    speed=speed,
                    action=action,
                    route_lane_ids=route_lanes,
                    lane_id=lane_id,
                    route_progress=progress,
                    lateral_offset=lateral_offset,
                )
                if restricted and action.is_lane_change and lane_id != target:
                    transition = self._lane_transition(current, action, map_, target)
                    if transition is not None:
                        current = transition
                        route_path, route_lanes, progress, end = self._select_route(current, map_)
            elif restricted:
                current = current.with_updates(speed=0.0, action=LimSimAction.KS)
            else:
                travel = speed * self.config.dt
                current = current.with_updates(
                    x=current.x + travel * np.cos(current.heading),
                    y=current.y + travel * np.sin(current.heading),
                    speed=speed,
                    action=action,
                )
            yield current

    def _centerline(self, map_: Map, lane_id) -> Optional[LineString]:
        key = (id(map_), lane_id)
        if key not in self._centerline_cache:
            lane = map_.lanes.get(lane_id)
            centerline = None if lane is None else lane.centerline()
            coords = None if centerline is None else np.asarray(centerline.coords, dtype=float)
            self._centerline_cache[key] = (
                LineString(coords) if coords is not None and len(coords) >= 2 else None
            )
        return self._centerline_cache[key]

    def _lane_transition(
        self, agent: AgentDecisionState, action: LimSimAction, map_: Optional[Map], target=None
    ) -> Optional[AgentDecisionState]:
        """Smoothly transition lane_id when the lateral offset crosses a lane boundary.

        Projects the current position onto the neighbor lane's centerline so the
        lateral offset stays continuous in the new frame.
        """

        if action not in {LimSimAction.LCL, LimSimAction.LCR}:
            return None
        if map_ is None or agent.lane_id is None or agent.lane_id not in map_.lanes:
            return None
        current_lane = map_.lanes[agent.lane_id]
        current_width = self._lane_width(current_lane)
        if action == LimSimAction.LCL and agent.lateral_offset <= current_width / 2.0:
            return None
        if action == LimSimAction.LCR and agent.lateral_offset >= -current_width / 2.0:
            return None

        next_lane_id = target if target is not None else lane_change_target(agent, action, map_)
        if next_lane_id is None:
            return None

        line = self._centerline(map_, next_lane_id)
        if line is None:
            return agent.with_updates(lane_id=next_lane_id)

        # Project the vehicle's current Cartesian position onto the neighbor
        # lane's centerline to get a continuous lateral offset in the new frame.
        next_progress = float(line.project(Point(agent.x, agent.y)))
        point = line.interpolate(next_progress)
        lookahead = line.interpolate(min(next_progress + 0.5, line.length))
        heading = spatial.normalize_angle(np.arctan2(lookahead.y - point.y, lookahead.x - point.x))

        # Signed distance from the neighbor centerline: continuous lateral offset.
        dx = agent.x - point.x
        dy = agent.y - point.y
        next_offset = float(-dx * np.sin(heading) + dy * np.cos(heading))

        return agent.with_updates(
            lane_id=next_lane_id, route_progress=next_progress, lateral_offset=next_offset
        )

    def _lane_width(self, lane) -> float:
        key = id(lane)
        if key in self._lane_width_cache:
            return self._lane_width_cache[key]
        if lane.left_side is None or lane.right_side is None:
            width = self.config.default_lane_width
            self._lane_width_cache[key] = width
            return width
        left = LineString(lane.left_side)
        right = LineString(lane.right_side)
        centerline = lane.centerline()
        centerline = np.asarray(centerline.coords, dtype=float) if centerline is not None else None
        if centerline is None or len(centerline) < 2:
            width = self.config.default_lane_width
            self._lane_width_cache[key] = width
            return width
        line = LineString(centerline)
        samples = np.linspace(0.0, line.length, num=5)
        widths = []
        for progress in samples:
            point = line.interpolate(progress)
            widths.append(point.distance(left) + point.distance(right))
        width = float(np.mean(widths)) if widths else self.config.default_lane_width
        self._lane_width_cache[key] = width
        return width

    def _next_lateral_offset(self, agent: AgentDecisionState, action: LimSimAction) -> float:
        if action == LimSimAction.LCL:
            return agent.lateral_offset + self.config.lateral_speed * self.config.dt
        if action == LimSimAction.LCR:
            return agent.lateral_offset - self.config.lateral_speed * self.config.dt
        return agent.lateral_offset

    def _nearest_route_index(self, agent: AgentDecisionState, map_: Map) -> int:
        """Return the index, within the route, of the lane closest to the vehicle."""

        point = Point(agent.x, agent.y)
        best_index, best_distance = 0, float("inf")
        for index, lane_id in enumerate(agent.route_lane_ids):
            lane = map_.lanes.get(lane_id)
            if lane is None:
                continue
            centerline = self._centerline(map_, lane_id)
            if centerline is None:
                continue
            distance = centerline.distance(point)
            if distance < best_distance:
                best_index, best_distance = index, distance
        return best_index

    def _select_route(
        self, agent: AgentDecisionState, map_: Optional[Map]
    ) -> Tuple[Optional[LineString], Tuple[str, ...], float, float]:
        if map_ is None or agent.lane_id is None or agent.lane_id not in map_.lanes:
            return None, agent.route_lane_ids, agent.route_progress, 0.0
        if abs(agent.lateral_offset) > self.config.max_lateral_offset_for_lane_rollout:
            return None, agent.route_lane_ids, agent.route_progress, 0.0

        if (
            agent.routing_participant is None
            and len(agent.route_lane_ids) > 1
            and agent.lane_id not in agent.route_lane_ids
        ):
            # Unrestricted replay snaps an off-route match back to the nearest route lane.
            idx = self._nearest_route_index(agent, map_)
            route_lanes = tuple(agent.route_lane_ids[idx : idx + self.config.max_routes_per_agent])
        else:
            route_lanes = route_for_agent(agent, map_, self.config)
        cache_key = (id(map_), route_lanes)
        if cache_key not in self._route_path_cache:
            centerlines = []
            for lane_id in route_lanes:
                centerline = self._centerline(map_, lane_id)
                centerlines.append(
                    None if centerline is None else np.asarray(centerline.coords, dtype=float)
                )
            path_array = polyline.concatenate(centerlines)
            self._route_path_cache[cache_key] = (
                LineString(path_array) if path_array is not None and len(path_array) >= 2 else None
            )
        route_path = self._route_path_cache[cache_key]
        if route_path is None:
            return None, route_lanes, 0.0, 0.0
        start = float(route_path.project(Point(agent.x, agent.y)))
        end = route_end(agent, map_, route_lanes, route_path, start)
        return route_path, route_lanes, start, end


def is_action_valid(agent: AgentDecisionState, action: LimSimAction, map_: Optional[Map]) -> bool:
    """Check map-topology feasibility for a high-level action."""

    if not action.is_lane_change:
        return True
    if map_ is None or agent.lane_id is None or agent.lane_id not in map_.lanes:
        return False
    if agent.routing_participant is not None:
        return lane_change_target(agent, action, map_) is not None
    direction = "left" if action == LimSimAction.LCL else "right"
    return SemanticMapQuery(map_).get_lane_change_permission(
        agent.lane_id, direction, s=agent.route_progress
    )
