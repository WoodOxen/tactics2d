# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Public LimSim-style behavior model entry point."""

from bisect import bisect_right
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from tactics2d.behavior.base import BehaviorModelBase
from tactics2d.behavior.results import TrajectoryRolloutResult
from tactics2d.behavior.selection import RegionSelector
from tactics2d.geometry import spatial
from tactics2d.map.element import Map
from tactics2d.participant.element import Vehicle
from tactics2d.participant.trajectory import Trajectory

from . import rollout
from .action import LimSimAction
from .config import LimSimConfig
from .decision_search import LimSimDecisionSearch
from .decision_state import AgentDecisionState, states_to_trajectory
from .frenet_planner import FrenetTrajectoryPlanner
from .interaction import InteractionGraph, first_collision_info
from .lane_follower import LaneFollower
from .scene import SceneBuilder


@dataclass
class LimSimPlanResult:
    """Output of the LimSim behavior model."""

    trajectories: Dict[object, Trajectory] = field(default_factory=dict)
    actions: Dict[object, LimSimAction] = field(default_factory=dict)
    groups: List[List[object]] = field(default_factory=list)
    root_nodes: Dict[Tuple[object, ...], object] = field(default_factory=dict)
    roi_agent_ids: List[object] = field(default_factory=list)
    background_agent_ids: List[object] = field(default_factory=list)


class LimSimBehaviorModel(BehaviorModelBase):
    """Reproduce LimSim's MCT-based interactive behavior layer on Tactics2D data."""

    def __init__(self, config: Optional[LimSimConfig] = None, parallel_workers: int = 0):
        self.config = config or LimSimConfig()
        self.parallel_workers = parallel_workers
        self.scene_builder = SceneBuilder(self.config)
        self.interaction_graph = InteractionGraph(self.config)
        self.decision_search = LimSimDecisionSearch(self.config)
        self.follower = LaneFollower(self.config)
        self.trajectory_planner = FrenetTrajectoryPlanner(self.config)

    def plan(
        self,
        participants: Dict[object, object],
        map_: Optional[Map],
        frame: int,
        route_map: Dict[object, Tuple[str, ...]],
        agent_ids: Optional[Iterable[object]] = None,
        background_agent_ids: Optional[Iterable[object]] = None,
        roi_center: Optional[Sequence[float]] = None,
        roi_radius: Optional[float] = None,
        roi_outer_radius: Optional[float] = None,
        ego_id: Optional[object] = None,
        last_planned_trajectories: Optional[Dict[object, Trajectory]] = None,
    ) -> LimSimPlanResult:
        """Plan future trajectories for active agents at one frame.

        Args:
            participants: Tactics2D traffic participants keyed by agent id.
            map_: Semantic map used for lane matching, route rollout, and
                conflict checks. If ``None``, map-dependent planning is skipped.
            frame: Current frame timestamp in milliseconds.
            route_map: ``{agent_id: (lane_id_0, lane_id_1, ...)}`` mapping
                each vehicle to its ordered lane sequence.  Pass an empty
                dict to fall back to pure lane-topology routing (successors
                are chosen arbitrarily — not recommended).
            agent_ids: Optional explicit ids to control. If omitted, all active
                vehicles are considered unless an RoI is requested.
            background_agent_ids: Optional explicit ids to predict as obstacles
                without controlling. This is useful when the source simulator
                already supplies its own region classification.
            roi_center: Center point used with ``roi_radius`` when no ``ego_id``
                is provided.
            roi_radius: Inner RoI radius. Vehicles inside this region are
                controlled by LimSim.
            roi_outer_radius: Optional outer RoI radius. Vehicles between the
                inner and outer radii are treated as background obstacles.
            ego_id: Optional participant id whose current position defines the
                RoI center.
            last_planned_trajectories: Previously planned trajectories used by
                the predictor to reuse committed lane-change plans.

        Returns:
            LimSimPlanResult containing planned trajectories plus LimSim-specific
            diagnostics such as actions, interaction groups, and RoI ids.
        """

        selected_ids = list(agent_ids) if agent_ids is not None else None
        background_ids = list(background_agent_ids) if background_agent_ids is not None else []
        if selected_ids is None and roi_radius is not None:
            if ego_id is not None:
                selection = RegionSelector.select_around_agent(
                    participants,
                    frame,
                    ego_id=ego_id,
                    radius=roi_radius,
                    outer_radius=roi_outer_radius,
                )
            elif roi_center is not None:
                selection = RegionSelector.select_by_radius(
                    participants,
                    frame,
                    center=roi_center,
                    radius=roi_radius,
                    outer_radius=roi_outer_radius,
                )
            else:
                raise ValueError("roi_center or ego_id must be provided when roi_radius is set.")
            selected_ids = selection.agent_ids
            background_ids = selection.background_agent_ids

        selected_ids = self._filter_controlled_vehicle_ids(participants, selected_ids)
        background_ids = self._filter_controlled_vehicle_ids(participants, background_ids)
        if background_ids:
            background = set(background_ids)
            selected_ids = [agent_id for agent_id in selected_ids if agent_id not in background]

        scene_states = self._filter_lane_matched_states(
            self.scene_builder.build(participants, map_, frame, selected_ids, route_map=route_map),
            map_,
        )
        background_states = self._filter_lane_matched_states(
            self.scene_builder.build(
                participants, map_, frame, background_ids, route_map=route_map
            ),
            map_,
        )
        background_ids = [agent_id for agent_id in background_ids if agent_id in background_states]
        groups = self.interaction_graph.build_groups(scene_states, map_)
        # The first group never needs predictions of itself. Later groups see its decisions.
        first_group = set(groups[0]) if groups else set()
        pending = {key: value for key, value in scene_states.items() if key not in first_group}
        background_trajectories = self._predict_obstacle_trajectories(
            map_, frame, background_states, last_planned_trajectories, background=True
        )
        scene_predictions = self._predict_obstacle_trajectories(
            map_, frame, pending, last_planned_trajectories
        )
        result = LimSimPlanResult(
            groups=groups,
            roi_agent_ids=list(scene_states.keys()),
            background_agent_ids=background_ids,
        )
        rough_trajectories = {}

        for group in groups:
            agents = [scene_states[agent_id] for agent_id in group]
            for agent_id in group:
                scene_predictions.pop(agent_id, None)
            group_obstacles = [
                *background_trajectories.values(),
                *rough_trajectories.values(),
                *scene_predictions.values(),
            ]
            if len(agents) == 1 and not self.config.search_single_agent_groups:
                agent = agents[0]
                action, rough = self._plan_single_agent(agent, map_, group_obstacles, time_ms=frame)
                result.actions[agent.agent_id] = action
                rough_trajectories[agent.agent_id] = rough
                continue

            actions, trajectories, root = self.decision_search.plan(
                agents, map_, obstacle_trajectories=group_obstacles
            )
            result.root_nodes[tuple(group)] = root
            for agent_id in group:
                result.actions[agent_id] = actions[agent_id]
                rough_trajectories[agent_id] = trajectories[agent_id]

        final_state_trajectories = {}
        for agent in scene_states.values():
            action = result.actions[agent.agent_id]
            planned_states = rough_trajectories[agent.agent_id]
            if self.config.use_frenet_refinement:
                obstacles = [*background_trajectories.values(), *final_state_trajectories.values()]
                obstacles.extend(
                    trajectory
                    for key, trajectory in rough_trajectories.items()
                    if key != agent.agent_id and key not in final_state_trajectories
                )
                if (
                    action.is_lane_change
                    or not planned_states
                    or any(
                        first_collision_info([planned_states, obstacle]) is not None
                        for obstacle in obstacles
                        if obstacle
                    )
                ):
                    planned_states = self.trajectory_planner.plan(
                        agent, action, map_, obstacles, time_ms=frame
                    )
                final_state_trajectories[agent.agent_id] = planned_states
            result.trajectories[agent.agent_id] = states_to_trajectory(
                agent.agent_id, planned_states, frame, self.config.dt
            )

        return result

    def predict(
        self,
        participants: Dict[object, object],
        map_: Optional[Map],
        frame: int,
        agent_ids: Optional[Iterable[object]] = None,
        route_map: Optional[Dict[object, Tuple[str, ...]]] = None,
        background_agent_ids: Optional[Iterable[object]] = None,
    ) -> Dict[object, Trajectory]:
        """Plan future trajectories for selected agents.

        Use `plan()` for LimSim-specific diagnostics. Supply `route_map` when the
        intended route is known. Without it, the planner follows lane topology
        and may take an unintended exit.

        Args:
            participants: Traffic participants keyed by agent ID.
            map_: Semantic map for lane matching, or None for map-free planning.
            frame: Current timestamp in milliseconds.
            agent_ids: Vehicles to control. Defaults to all eligible vehicles.
            route_map: Lane sequences by vehicle ID. Defaults to None.
            background_agent_ids: Vehicles to predict as obstacles, not control. Defaults to None.
        """

        return self.plan(
            participants,
            map_,
            frame,
            route_map=route_map if route_map is not None else {},
            agent_ids=agent_ids,
            background_agent_ids=background_agent_ids,
        ).trajectories

    def rollout(
        self,
        participants: Dict[object, object],
        map_: Optional[Map],
        ego_id: object,
        start_frame: Optional[int] = None,
        controlled_ids: Optional[Iterable[object]] = None,
        *,
        horizon_ms: Optional[int] = None,
        route_map: Optional[Dict[object, Tuple[str, ...]]] = None,
    ) -> TrajectoryRolloutResult:
        """Replay one vehicle's future in a receding-horizon loop.

        ``controlled_ids`` names every vehicle to re-simulate; the ego must be a
        member. Defaulting to None replays the ego alone. Uncontrolled vehicles
        follow the recording as background obstacles. Missing predictions for
        controlled vehicles raise ValueError rather than extending the last pose.
        """

        return rollout.LimSimRolloutRunner(self, self.config, horizon_ms=horizon_ms).run(
            participants,
            map_,
            ego_id,
            start_frame=start_frame,
            route_map=route_map,
            controlled_ids=controlled_ids,
        )

    def _filter_controlled_vehicle_ids(
        self, participants: Dict[object, object], agent_ids: Optional[Iterable[object]]
    ) -> list:
        """Keep LimSim-controlled agents aligned with vehicle-only semantics."""

        if agent_ids is None:
            agent_ids = participants.keys()
        return [
            agent_id for agent_id in agent_ids if isinstance(participants.get(agent_id), Vehicle)
        ]

    def _filter_lane_matched_states(
        self, states: Dict[object, AgentDecisionState], map_: Optional[Map]
    ) -> Dict[object, AgentDecisionState]:
        """Keep matched vehicles and those stopped by a lane restriction."""

        if map_ is None:
            return states
        return {
            agent_id: state
            for agent_id, state in states.items()
            if state.lane_id is not None or state.routing_participant is not None
        }

    def _predict_obstacle_trajectories(
        self, map_, frame, states, last_planned, *, background=False
    ):
        """Reuse future states from the previous plan or fall back to lane following."""
        last_planned = last_planned or {}
        trajectories = {}
        for agent_id, state in states.items():
            if background:
                state = state.with_updates(is_background=True)
            cached = last_planned.get(agent_id)
            predicted = self._trajectory_to_decision_states(cached, state, frame) if cached else []
            trajectories[agent_id] = predicted or self.follower.rollout(
                state, LimSimAction.KS, map_
            )
        return trajectories

    def _trajectory_to_decision_states(self, trajectory, reference_state, frame):
        states = []
        previous_progress = reference_state.route_progress
        start = bisect_right(trajectory.frames, frame)
        cos, sin = np.cos(reference_state.heading), np.sin(reference_state.heading)
        for timestamp in trajectory.frames[start : start + self.config.horizon_steps]:
            raw_state = trajectory.get_state(timestamp)
            dx = raw_state.x - reference_state.x
            dy = raw_state.y - reference_state.y
            projected_progress = reference_state.route_progress + dx * cos + dy * sin
            previous_progress = max(previous_progress, projected_progress)
            states.append(
                reference_state.with_updates(
                    x=raw_state.x,
                    y=raw_state.y,
                    heading=spatial.normalize_angle(raw_state.heading),
                    speed=max(raw_state.speed or 0.0, 0.0),
                    route_progress=previous_progress,
                )
            )
        return states

    def _plan_single_agent(self, agent, map_, background_trajectories, time_ms):
        """Reuse the winning lane-following rollout, keeping Frenet refinement separate."""
        candidates = [
            action
            for action in self.config.candidate_actions
            if action in {LimSimAction.KS, LimSimAction.AC, LimSimAction.DC}
        ]
        if not background_trajectories:
            return LimSimAction.KS, self.follower.rollout(agent, LimSimAction.KS, map_)

        best_action = LimSimAction.KS
        best_rough = None
        best_reward = float("-inf")
        for action in candidates:
            if self.config.use_frenet_refinement:
                trajectory = self.trajectory_planner.plan(
                    agent, action, map_, background_trajectories, time_ms=time_ms
                )
            else:
                trajectory = self.follower.rollout(agent, action, map_)
            reward = self.decision_search.reward.evaluate(
                [agent], {agent.agent_id: trajectory}, background_trajectories
            )
            if reward > best_reward:
                best_reward = reward
                best_action = action
                if not self.config.use_frenet_refinement:
                    best_rough = trajectory
        if best_rough is None:
            best_rough = self.follower.rollout(agent, best_action, map_)
        return best_action, best_rough
