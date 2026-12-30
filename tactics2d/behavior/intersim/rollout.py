# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Receding-horizon closed-loop replay for the InterSim behavior model."""

import math
from copy import copy
from dataclasses import field
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

from tactics2d.geometry import spatial
from tactics2d.map.element import Map
from tactics2d.participant.trajectory import State, Trajectory
from tactics2d.routing.graph_builder import geometric_successor_links

from ..joint_replay import JointReplayState
from ..results import BehaviorRolloutResult, rollout_result
from ..rollout_metrics import pose_available
from ..selection import validate_controlled_ids
from ..trajectory_processing import resample_participants
from . import relation_decider
from .config import InterSimConfig
from .relation_geometry import AgentBody, check_released_overlap

# Adapted from InterSim (github.com/Tsinghua-MARS-Lab/InterSim), MIT,
# Copyright (c) 2022 Tsinghua MARS Lab.

_SNAP_RADIUS = 150.0


@rollout_result
class InterSimRolloutResult(BehaviorRolloutResult):
    """Per-scenario closed-loop outcome and its collision metrics."""

    offroad_scenarios: int = 0
    end_index: int = 0
    relevant_ids: List[object] = field(default_factory=list)
    # Final per-index poses (x, y, z, yaw; all -1 for a missing row) per agent.
    poses: Dict[object, np.ndarray] = field(default_factory=dict)


class ReplayState(JointReplayState):
    """Configure the shared replay clock and body extents for InterSim."""

    @classmethod
    def from_participants(
        cls, config: InterSimConfig, participants, base_frame_ms: int
    ) -> "ReplayState":
        state = cls(
            participants,
            base_frame_ms,
            config.step_ms,
            config.scenario_steps,
            (config.default_vehicle_length, config.default_vehicle_width),
        )
        state.config = config
        return state


def _build_replay_snapshot(
    state: ReplayState, ego_id, current: int, goals: Dict[object, Optional[Tuple[float, float]]]
) -> Dict[object, object]:
    """Build a one-state participant snapshot around the ego at a frame."""

    return {
        agent_id: _wrap_at(
            state,
            state.participants[agent_id],
            agent_id,
            state.poses[agent_id][current],
            state.frame(current),
            state.speed_at(agent_id, current, range(5, 0, -1), state.step_ms / 1000),
            _recent_intent_speed(state, agent_id, current),
            goals.get(agent_id),
        )
        for agent_id in state.nearby(ego_id, current, _SNAP_RADIUS)
    }


def _find_relevant_agent_ids(
    state: ReplayState,
    ego_id,
    current: int,
    horizon: int,
    previous_ids: Optional[Iterable[object]] = None,
) -> List[object]:
    """Grow the persistent relevant set over future body collisions."""

    ids = list(state.poses)
    index = {key: i for i, key in enumerate(ids)}
    result = (
        list(dict.fromkeys(key for key in previous_ids if key in index))
        if previous_ids is not None
        else []
    )
    if ego_id not in result:
        result.append(ego_id)
    start = current + 1
    stop = min(state.config.scenario_steps, start + horizon)
    if start >= stop or len(result) == len(ids):
        return result

    # One time-by-agent window, not a dense agent-by-agent collision matrix.
    poses = np.stack([state.poses[key][start:stop] for key in ids], axis=1)
    dims = [(max(1.0, state.dims[k][0]), max(1.0, state.dims[k][1])) for k in ids]
    lengths, widths = zip(*dims)
    radii = 0.5 * 0.7 * np.hypot(lengths, widths)
    visible = pose_available(poses)
    queue = [index[key] for key in result]
    seen = np.zeros(len(ids), dtype=bool)
    seen[queue] = True

    def body(step, i):
        x, y, _, yaw = poses[step, i]
        return AgentBody(float(x), float(y), float(yaw), *dims[i])

    while queue and len(result) < len(ids):
        i = queue.pop()
        dx = poses[:, :, 0] - poses[:, i : i + 1, 0]
        dy = poses[:, :, 1] - poses[:, i : i + 1, 1]
        radius = radii[i] + radii
        near = dx * dx + dy * dy <= radius * radius
        # Row-major traversal preserves first contact time, then participant order.
        for step, j in zip(*np.nonzero(near & visible & visible[:, i : i + 1] & ~seen)):
            if not seen[j] and check_released_overlap(body(step, i), body(step, j), yaw_sign=-1.0):
                seen[j] = True
                queue.append(j)
                result.append(ids[j])
    return result


def _commit_trajectory(state: ReplayState, agent_id, trajectory, current: int) -> None:
    """Commit an InterSim plan through the experiment instrumentation entry point."""
    state.commit(agent_id, trajectory, current)


def _ego_collision_kind_at(state: ReplayState, ego_id, index: int) -> Optional[int]:
    """Classify an ego collision with InterSim's released approximation.

    Returns:
        ``0`` for front, ``1`` for side, ``2`` for rear, or ``None`` when the
        ego does not overlap any other body at ``index``.
    """

    def body(agent_id, pose):
        length, width = state.dims[agent_id]
        return AgentBody(
            float(pose[0]), float(pose[1]), float(pose[3]), max(1.0, length), max(1.0, width)
        )

    ego_pose = state.poses[ego_id][index]
    if not pose_available(ego_pose):
        return None
    ego = body(ego_id, ego_pose)
    # The released test is asymmetric: the later participant checks the earlier one.
    before_ego = True
    for agent_id, poses in state.poses.items():
        if agent_id == ego_id:
            before_ego = False
            continue
        pose = poses[index]
        if not pose_available(pose):
            continue
        other = body(agent_id, pose)
        checking, target = (ego, other) if before_ego else (other, ego)
        if not check_released_overlap(checking, target, yaw_sign=1.0):
            continue
        yaw_diff = spatial.normalize_angle(target.yaw - checking.yaw)
        if -math.pi / 6.0 < yaw_diff < math.pi / 6.0:
            return 2
        if yaw_diff > -5.0 * math.pi / 6.0:
            return 1
        return 0
    return None


def _recent_intent_speed(state: ReplayState, agent_id, current: int) -> float:
    """Return the agent's own recent cruising speed (no future used)."""

    config = state.config
    poses = state.poses
    best = 0.0
    for index in range(max(0, current - 10), current):
        if index + 1 >= config.scenario_steps:
            break
        pose_i = poses[agent_id][index]
        pose_j = poses[agent_id][index + 1]
        if not pose_available(pose_i) or not pose_available(pose_j):
            continue
        speed = float(np.hypot(pose_j[0] - pose_i[0], pose_j[1] - pose_i[1])) / (
            state.step_ms / 1000
        )
        best = max(best, speed)
    return best


def _wrap_at(
    state: ReplayState,
    participant,
    agent_id,
    pose,
    frame_ms: int,
    speed: float,
    intent_speed: float,
    goal,
):
    """Rebuild one participant as a single-state wrapper at ``frame_ms``."""

    length, width = state.dims[agent_id]
    heading = spatial.normalize_angle(float(pose[3]))
    trajectory = Trajectory(id_=agent_id, fps=1000.0 / state.step_ms, stable_freq=True)
    trajectory.add_state(
        State(
            frame=int(frame_ms),
            x=float(pose[0]),
            y=float(pose[1]),
            heading=heading,
            vx=speed * np.cos(heading),
            vy=speed * np.sin(heading),
        )
    )
    cls = type(participant)
    wrapper = cls(agent_id, participant.type_, trajectory=trajectory, length=length, width=width)
    current = state.index(frame_ms)
    route_poses = []
    # The released rerouter samples the current mutable trajectory every ten
    # frames to disambiguate branches.  Carry the same compact hint through the
    # one-state snapshot instead of discarding all route context.
    for offset in range(10, 50, 10):
        index = current + offset
        if index >= state.config.scenario_steps:
            break
        route_pose = state.poses[agent_id][index]
        if not pose_available(route_pose):
            continue
        route_poses.append(route_pose[[0, 1, 3]].copy())
    if route_poses:
        wrapper.route_poses = np.asarray(route_poses, dtype=float)
    if goal is not None:
        wrapper.goal_xy = goal
    if intent_speed > 0.0:
        wrapper.intent_speed = intent_speed
    return wrapper


def _augmented_map(map_: Map, respect_lane_access: bool) -> Map:
    """Add gap links to local lane copies without changing the caller's topology."""

    augmented = copy(map_)
    augmented.lanes = map_.lanes.copy()
    for source_id, target_id in geometric_successor_links(map_):
        source = map_.lanes[source_id]
        if respect_lane_access and (
            source.successors
            or target_id in source.left_neighbors
            or target_id in source.right_neighbors
        ):
            continue
        if augmented.lanes[source_id] is source:
            augmented.lanes[source_id] = copy(source)
            augmented.lanes[source_id].successors = source.successors.copy()
        augmented.lanes[source_id].successors.add(target_id)
    return augmented


class InterSimRolloutRunner:
    """Replay a scenario closed-loop around one ego.

    Attributes:
        model (InterSimBehaviorModel): The model being replayed.
        config (InterSimConfig): The model's configuration.
    """

    def __init__(self, model, config: Optional[InterSimConfig] = None):
        """Initialize the runner.

        Args:
            model (InterSimBehaviorModel): The model to replay, exposing ``predict``.
            config (Optional[InterSimConfig], optional): Configuration to replay with.
                Defaults to None, which uses the model's own.
        """

        self.model = model
        self.config = config if config is not None else model.config

    def run(
        self,
        participants: Dict[object, object],
        map_: Optional[Map],
        ego_id: object,
        start_frame: Optional[int] = None,
        controlled_ids: Optional[Iterable[object]] = None,
        *,
        plan_ego: bool = True,
        deferred_ego_trajectory: Optional[Trajectory] = None,
    ) -> InterSimRolloutResult:
        """Replay the scenario closed-loop and return its outcome.

        Args:
            participants (Dict): All participants in the scenario.
            map_ (Optional[Map]): The map. None falls back to straight paths.
            ego_id (object): The agent the loop is centered on.
            start_frame (Optional[int], optional): Time stamp of index 0, in
                milliseconds. Defaults to None, which uses the scenario's own
                first observed frame - pass this only for a scenario whose frames
                are stamped relative to another origin.
            controlled_ids (Optional[Iterable], optional): The exact set of
                agents to plan and commit each cycle. Defaults to None, which
                grows the set from the ego over future body collisions. When
                given, *ego_id* must be a member; the ego keeps its meaning as
                the loop's center, the snapshot anchor and the agent collisions
                are attributed to.
            plan_ego (bool, optional): Whether this runner replans the ego.
                Defaults to true; false keeps an externally supplied ego path.
            deferred_ego_trajectory (Optional[Trajectory], optional): External
                ego states installed after the first relevance scan. Defaults
                to None.

        Returns:
            The closed-loop outcome with its metrics and final per-index poses.

        Raises:
            ValueError: If *controlled_ids* is given without *ego_id* in it.
        """

        controlled_ids = validate_controlled_ids(ego_id, controlled_ids)
        participants = resample_participants(participants, self.config.step_ms)
        if start_frame is None:
            start_frame = int(participants[ego_id].trajectory.first_frame)
        state = ReplayState.from_participants(self.config, participants, start_frame)
        deferred_ego_poses = None
        if deferred_ego_trajectory is not None:
            deferred_ego_poses = state.poses[ego_id].copy()
            state.load_recording(deferred_ego_poses, deferred_ego_trajectory)
        goals: Dict[object, Optional[Tuple[float, float]]] = {
            agent_id: (
                (participant.trajectory.last_state.x, participant.trajectory.last_state.y)
                if participant.trajectory.last_state is not None
                else None
            )
            for agent_id, participant in participants.items()
        }
        if self.config.augment_lane_graph and map_ is not None:
            map_ = _augmented_map(map_, self.config.respect_lane_access)
        steps = self.config.scenario_steps
        warmup = self.config.planning_warmup_steps
        interval = self.config.planning_interval

        relevant_union: List[object] = []
        collision = None
        end_index = min(89, steps - 1)

        current = 1
        first_planning = True
        cycles = 0
        while current <= end_index:
            if (current - warmup) >= 0 and (current - warmup) % interval == 0:
                relevant = self._plan_once(
                    state,
                    map_,
                    ego_id,
                    current,
                    goals,
                    controlled_ids,
                    plan_ego,
                    deferred_ego_poses if first_planning else None,
                    relevant_union,
                )
                first_planning = False
                cycles += 1
                for agent_id in relevant:
                    if agent_id not in relevant_union:
                        relevant_union.append(agent_id)
            collision = _ego_collision_kind_at(state, ego_id, current)
            if collision is not None:
                end_index = current
                break
            current += 1

        # The released progress metric includes ego, but relevant_ids excludes it.
        return InterSimRolloutResult(
            ego_id=ego_id,
            end_index=end_index,
            requested_ids=controlled_ids,
            cycles=cycles,
            relevant_ids=relevant_union,
            termination_reason="ego_collision" if collision is not None else "completed",
            **state.result_fields(relevant_union, end_index, collision, [*relevant_union, ego_id]),
        )

    def _plan_once(
        self,
        state,
        map_,
        ego_id,
        current,
        goals,
        controlled_ids=None,
        plan_ego=True,
        deferred_ego_poses=None,
        previous_relevant=None,
    ):
        """Plan ego first, then its relevant environment, and commit both.

        When *controlled_ids* is given it replaces the collision-grown
        relevant set entirely.
        """

        horizon = self.config.horizon_steps
        frame_ms = state.frame(current)
        if controlled_ids is None:
            relevant = _find_relevant_agent_ids(
                state, ego_id, current, horizon, previous_ids=previous_relevant
            )
        else:
            relevant = list(controlled_ids)
        decider = None
        if self.config.relation_mode == "nn":
            relation_poses = (
                {agent_id: poses.copy() for agent_id, poses in state.poses.items()}
                if deferred_ego_poses is not None
                else state.poses
            )
            decider = relation_decider.build_relation_decider(
                self.config, relation_poses, state.types, map_, ego_id, current
            )
        if deferred_ego_poses is not None:
            state.poses[ego_id][current:] = deferred_ego_poses[current:]
        nearby = _build_replay_snapshot(state, ego_id, current, goals)
        if not nearby:
            return []

        if plan_ego:
            ego_trajectories = self.model.predict(
                nearby, map_, frame_ms, agent_ids=[ego_id], decider=decider
            )
            if ego_id in ego_trajectories:
                _commit_trajectory(state, ego_id, ego_trajectories[ego_id], current)

        env_ids = [agent_id for agent_id in relevant if agent_id != ego_id and agent_id in nearby]
        if env_ids:
            env_trajectories = self.model.predict(
                nearby, map_, frame_ms, agent_ids=env_ids, decider=decider
            )
            for agent_id, trajectory in env_trajectories.items():
                _commit_trajectory(state, agent_id, trajectory, current)
        # InterSim's released metrics call every collision-grown relevant
        # object "controlled", including non-vehicles that the planner leaves
        # on playback. Preserve that result semantics independently of which
        # objects produced a new trajectory in this planning step.
        return [agent_id for agent_id in relevant if agent_id != ego_id]
