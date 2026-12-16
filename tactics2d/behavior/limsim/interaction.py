# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Interaction grouping and conflict checks."""

from itertools import combinations, product
from typing import Dict, List, Optional, Sequence, Tuple

from tactics2d.geometry import spatial
from tactics2d.map.element import Map

from .config import LimSimConfig
from .decision_state import AgentDecisionState


class InteractionGraph:
    """Find connected groups of mutually relevant agents."""

    def __init__(self, config: LimSimConfig):
        self.config = config

    def build_groups(
        self, states: Dict[object, AgentDecisionState], map_: Optional[Map] = None
    ) -> List[List[object]]:
        """Build interaction groups with LimSim-style topology-aware rules."""

        agent_ids = list(states.keys())
        adjacency = {agent_id: set() for agent_id in agent_ids}
        for index, source_id in enumerate(agent_ids):
            for target_id in agent_ids[index + 1 :]:
                if self._has_interaction(states[source_id], states[target_id], map_):
                    adjacency[source_id].add(target_id)
                    adjacency[target_id].add(source_id)

        groups = []
        unseen = set(agent_ids)
        while unseen:
            start = unseen.pop()
            stack = [start]
            group = [start]
            while stack:
                current = stack.pop()
                for neighbor in adjacency[current]:
                    if neighbor in unseen:
                        unseen.remove(neighbor)
                        stack.append(neighbor)
                        group.append(neighbor)
            groups.extend(self._split_large_group(group, states))
        return groups

    def _split_large_group(
        self, group: List[object], states: Dict[object, AgentDecisionState]
    ) -> List[List[object]]:
        if len(group) <= self.config.max_group_size:
            return [group]

        ordered = sorted(group, key=lambda agent_id: states[agent_id].speed, reverse=True)
        return [
            ordered[index : index + self.config.max_group_size]
            for index in range(0, len(ordered), self.config.max_group_size)
        ]

    def _has_interaction(
        self, source: AgentDecisionState, target: AgentDecisionState, map_: Optional[Map]
    ) -> bool:
        distance = spatial.euclidean_distance(source.location, target.location)
        if distance <= self.config.conflict_distance:
            return True

        if map_ is None or source.lane_id is None or target.lane_id is None:
            return distance <= self.config.interaction_distance

        lane_i = map_.lanes.get(source.lane_id)
        lane_j = map_.lanes.get(target.lane_id)
        if lane_i is None or lane_j is None:
            return distance <= self.config.interaction_distance

        if self._is_junction_like(lane_i) or self._is_junction_like(lane_j):
            return distance <= self.config.junction_interaction_distance

        if source.lane_id == target.lane_id:
            return self._longitudinally_close(source, target)

        if target.lane_id in lane_i.successors:
            gap = self._successor_gap(source, target, lane_i)
            return gap <= self._dynamic_interaction_distance(source)

        if source.lane_id in lane_j.successors:
            gap = self._successor_gap(target, source, lane_j)
            return gap <= self._dynamic_interaction_distance(target)

        if target.lane_id in lane_i.left_neighbors | lane_i.right_neighbors:
            if abs(source.route_progress - target.route_progress) > source.length + target.length:
                return False
            return (
                source.action.is_lane_change
                or target.action.is_lane_change
                or distance <= (source.length + target.length)
            )

        # Topology is available and no relation matched: treat the pair as
        # non-interacting.
        return False

    def _longitudinally_close(self, source: AgentDecisionState, target: AgentDecisionState) -> bool:
        rear, front = (source, target)
        if source.route_progress > target.route_progress:
            rear, front = target, source
        gap = front.route_progress - rear.route_progress
        return gap <= self._dynamic_interaction_distance(rear)

    def _dynamic_interaction_distance(self, agent: AgentDecisionState) -> float:
        return self.config.same_lane_time_headway * agent.speed + agent.length

    def _successor_gap(
        self, rear: AgentDecisionState, front: AgentDecisionState, rear_lane
    ) -> float:
        return max(rear_lane.length - rear.route_progress, 0.0) + front.route_progress

    def _is_junction_like(self, lane) -> bool:
        tags = lane.custom_tags or {}
        subtype = (lane.subtype or "").lower()
        return bool(tags.get("junction")) or "junction" in subtype or "intersection" in subtype


def first_collision_info(
    trajectories: Sequence[Sequence[AgentDecisionState]],
) -> Optional[Tuple[int, AgentDecisionState, AgentDecisionState]]:
    """Return the first colliding step and states, if any."""

    if len(trajectories) < 2:
        return None
    for step, states in enumerate(zip(*trajectories)):
        for source, target in combinations(states, 2):
            radius = source.radius + target.radius
            if abs(source.x - target.x) > radius or abs(source.y - target.y) > radius:
                continue
            if spatial.euclidean_distance(source.location, target.location) > radius:
                continue
            if source.footprint.intersects(target.footprint):
                return step, source, target
    return None


def trajectory_safety_summary(
    trajectories: Sequence[Sequence[AgentDecisionState]], *, prefixes=None
) -> Tuple[Optional[Tuple[int, AgentDecisionState, AgentDecisionState]], float, float]:
    """Compute pairwise safety once, optionally retaining the result after each step."""
    if len(trajectories) < 2 and prefixes is None:
        return None, float("inf"), 0.0
    steps = min(map(len, trajectories), default=0)
    return _safety_summary(trajectories, None, steps, prefixes)


def cross_trajectory_safety_summary(
    source_trajectories: Sequence[Sequence[AgentDecisionState]],
    target_trajectories: Sequence[Sequence[AgentDecisionState]],
    steps: Optional[int] = None,
) -> Tuple[Optional[Tuple[int, AgentDecisionState, AgentDecisionState]], float, float]:
    """Compute safety statistics between two disjoint trajectory sets."""
    sources = [track for track in source_trajectories if track]
    targets = [track for track in target_trajectories if track]
    if not sources or not targets:
        return None, float("inf"), 0.0
    available = min(map(len, sources + targets))
    return _safety_summary(sources, targets, available if steps is None else min(steps, available))


def _safety_summary(sources, targets, steps, prefixes=None):
    """Keep chronological pair order so that closing penalties sum identically."""
    min_distance = float("inf")
    closing_factor = 0.0
    for step in range(steps):
        states = [track[step] for track in sources]
        if targets is None:
            pairs = combinations(states, 2)
        else:
            pairs = product(states, (track[step] for track in targets))
        for source, target in pairs:
            # A collision between two background predictions would zero every candidate's reward.
            if source.is_background and target.is_background:
                continue
            if source.lane_id == target.lane_id:
                rear, front = source, target
                if rear.route_progress > front.route_progress:
                    rear, front = front, rear
                gap = front.route_progress - rear.route_progress
                closing_speed = rear.speed - front.speed
                safe_gap = rear.length + max(rear.speed, 0.0)
                if closing_speed > 0.0 and gap < safe_gap:
                    closing_factor += closing_speed * (safe_gap - gap)

            # A distant pair cannot collide or reduce the running minimum.
            radius = source.radius + target.radius
            bound = max(radius, min_distance)
            if abs(source.x - target.x) > bound or abs(source.y - target.y) > bound:
                continue
            distance = spatial.euclidean_distance(source.location, target.location)
            min_distance = min(min_distance, distance)
            if distance > radius:
                continue
            if source.footprint.intersects(target.footprint):
                result = (step, source, target), min_distance, closing_factor
                if prefixes is not None:
                    for length in range(step + 1, steps + 1):
                        prefixes[length] = result
                return result
        if prefixes is not None:
            prefixes[step + 1] = None, min_distance, closing_factor
    return None, min_distance, closing_factor
