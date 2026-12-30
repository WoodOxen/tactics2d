# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Public InterSim-style relation-driven behavior model."""

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional

import numpy as np

from tactics2d.behavior.base import BehaviorModelBase
from tactics2d.geometry import spatial
from tactics2d.map.element import Map
from tactics2d.map.query import SemanticMapQuery
from tactics2d.participant.trajectory import State, Trajectory

from ..rollout_metrics import pose_available
from . import scene
from .config import InterSimConfig
from .planner import (
    arcs_from_speeds,
    cruise_with_corner_caps,
    deceleration_speeds,
    limit_approach_speeds,
    polyline_nearest_s,
    yield_speeds,
)
from .relation_geometry import AgentBody, Edge, check_body_collision, detect_relation_edges
from .rollout import InterSimRolloutResult, InterSimRolloutRunner
from .scene import AgentRecord

# Adapted from InterSim (github.com/Tsinghua-MARS-Lab/InterSim), MIT,
# Copyright (c) 2022 Tsinghua MARS Lab.

# Below this distance to the conflict the reactor stops outright instead of yielding.
_MIN_DISTANCE_TO_TRAVEL = 4.0
# Arrival gap treated as a tie by "directed_tie": both agents yield.
_NO_EDGE_TIE_FRAMES = 3
# Frame window bounding the relation pair scan.
_COLLISION_GAP = 12


@dataclass
class InterSimPlanResult:
    """Output of one InterSim-style planning update.

    ``relations`` holds the directed ``[influencer -> reactor]`` conflict graph
    and ``actions`` tags every planned scene agent as ``"follow"`` or ``"yield"``.
    """

    trajectories: Dict[object, Trajectory] = field(default_factory=dict)
    relations: List[Edge] = field(default_factory=list)
    actions: Dict[object, str] = field(default_factory=dict)
    scene_agent_ids: List[object] = field(default_factory=list)


class InterSimBehaviorModel(BehaviorModelBase):
    """Plan interactions with explicit directed relations on Tactics2D data.

    Each requested vehicle rolls a lane-following (or constant-velocity)
    baseline; overlaps become directed relations that brake the reactor.
    """

    def __init__(self, config: Optional[InterSimConfig] = None):
        self.config = config or InterSimConfig()
        if self.config.relation_mode not in ("directed", "directed_tie", "yield_all", "nn"):
            raise ValueError(
                "relation_mode must be 'directed', 'directed_tie', 'yield_all', or 'nn', "
                f"got {self.config.relation_mode!r}."
            )

    # -- public interface -------------------------------------------------

    def plan(
        self,
        participants: Dict[object, object],
        map_: Optional[Map],
        frame: int,
        agent_ids: Optional[Iterable[object]] = None,
        decider=None,
    ) -> InterSimPlanResult:
        """Plan collision-free future trajectories for the requested agents.

        Args:
            participants (Dict): All participants in the scenario.
            map_ (Optional[Map]): The map. None falls back to straight paths.
            frame (int): The current frame number. The unit is millisecond (ms).
            agent_ids (Iterable, optional): The agents to plan; all vehicles when
                None. Defaults to None.
            decider (Callable, optional): Direction arbiter for
                ``relation_mode="nn"``, used by the closed-loop runner. Defaults
                to None.

        Returns:
            The planned trajectories together with the detected relations and
            per-agent follow/yield actions.
        """

        # Preserve request order and reuse one-shot iterables when selecting outputs.
        requested = None if agent_ids is None else dict.fromkeys(agent_ids)
        records = scene.build_scene_records(self.config, participants, frame, requested)
        result = InterSimPlanResult(
            scene_agent_ids=[record.agent_id for record in records.values()]
        )
        if not records:
            return result

        passable = {}
        for record in records.values():
            participant = record.routing_participant
            if map_ is not None and participant is not None and participant not in passable:
                passable[participant] = SemanticMapQuery(map_).passable_lane_ids(participant)
            record.s0 = record.build_reference_path(
                self.config, map_, candidate_lane_ids=passable.get(participant)
            )

        baseline = {agent_id: self._baseline_speeds(record) for agent_id, record in records.items()}
        poses = {
            agent_id: self._poses(record, baseline[agent_id])
            for agent_id, record in records.items()
        }
        shapes = {agent_id: (record.length, record.width) for agent_id, record in records.items()}
        is_vehicle = {agent_id: record.is_vehicle for agent_id, record in records.items()}

        edges = detect_relation_edges(poses, shapes, is_vehicle, max_gap=_COLLISION_GAP)
        result.relations = list(edges)

        final_speeds, yielded = self._resolve_conflicts(records, baseline, edges, decider=decider)
        self._apply_traffic_lights(records, final_speeds, yielded, frame, map_)

        for agent_id, record in records.items():
            result.actions[agent_id] = "yield" if agent_id in yielded else "follow"
            if not record.is_vehicle or (requested is not None and agent_id not in requested):
                continue
            speeds = final_speeds[agent_id]
            result.trajectories[agent_id] = self._to_trajectory(
                record, speeds, self._poses(record, speeds), frame
            )
        return result

    def predict(
        self,
        participants: Dict[object, object],
        map_: Optional[Map],
        frame: int,
        agent_ids: Optional[Iterable[object]] = None,
        decider=None,
    ) -> Dict[object, Trajectory]:
        """Plan future trajectories for selected agents.

        Shared behavior-model interface. Use `plan()` when the directed
        relations and per-agent actions are needed.
        """

        return self.plan(
            participants, map_, frame, agent_ids=agent_ids, decider=decider
        ).trajectories

    # -- rollout and conflict resolution ---------------------------------

    def _baseline_speeds(self, record: AgentRecord) -> np.ndarray:
        """Return a cruise profile accelerating toward the target speed."""

        config = self.config
        if not record.is_vehicle:
            return np.full(config.horizon_steps + 1, record.v0, dtype=float)
        target = max(record.v0, config.cruise_speed)
        if record.intent_speed:
            target = max(target, float(record.intent_speed))
        if record.speed_limit:
            target = max(target, min(float(record.speed_limit), config.max_target_speed))
        target = min(target, config.max_target_speed)
        accel = min(config.cruise_accel, record.max_accel)
        if record.path is None:
            return np.zeros(config.horizon_steps + 1)
        speeds = cruise_with_corner_caps(
            record.path.points,
            record.s0,
            record.v0,
            target,
            accel,
            config.max_target_speed,
            config.dt,
            config.horizon_steps,
        )
        if record.stop_distance is not None:
            return limit_approach_speeds(speeds, record.stop_distance, config.dt, record.max_decel)
        return speeds

    def _poses(self, record: AgentRecord, speeds: np.ndarray) -> np.ndarray:
        if record.path is None:
            return np.tile([record.x, record.y, 0.0, record.heading], (len(speeds), 1))
        arcs = record.s0 + arcs_from_speeds(speeds, self.config.dt)
        return record.path.sample_poses(arcs)

    def _resolve_conflicts(self, records, baseline, edges, decider=None):
        """Return the braked speed profiles and the set of yielding agents.

        Args:
            records (Dict): The scene records keyed by agent id.
            baseline (Dict): The unbraked speed profiles.
            edges (List): The directed relations detected on the baselines.
            decider (Callable, optional): Direction arbiter used when
                ``relation_mode="nn"``. Defaults to None.

        Returns:
            A tuple of the final speed profiles and the yielding agent ids.
        """

        config = self.config
        horizon = config.horizon_steps
        final_speeds = dict(baseline)
        yielded: set = set()

        # Map each potential reactor to the influencers it must brake for; in
        # "nn" mode the optional ``decider`` overrides the direction per pair.
        yield_edges = {(edge.influencer, edge.reactor) for edge in edges}
        reactor_influencers: Dict[object, List[object]] = {}
        if config.relation_mode == "nn" and decider is not None and hasattr(decider, "decide_many"):
            decision_pairs = []
            seen_pairs = set()
            for edge in edges:
                first, second = tuple(sorted((edge.influencer, edge.reactor), key=str))
                pair = (first, second)
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)
                if records[first].is_vehicle and records[second].is_vehicle:
                    decision_pairs.extend([(first, second), (second, first)])
            decider.decide_many(decision_pairs)
        handled_pairs = set()
        for edge in edges:
            if config.relation_mode in ("directed", "directed_tie", "nn"):
                a, b = edge.influencer, edge.reactor
                if not (records[a].is_vehicle and records[b].is_vehicle):
                    if records[edge.reactor].is_vehicle:
                        reactor_influencers.setdefault(edge.reactor, []).append(edge.influencer)
                    continue
                pair = tuple(sorted((a, b), key=str))
                if pair in handled_pairs:
                    continue
                handled_pairs.add(pair)
                first, second = pair
                actor_yields = (second, first) in yield_edges
                partner_yields = (first, second) in yield_edges
                if (
                    config.relation_mode == "directed_tie"
                    and abs(edge.frame_diff) <= _NO_EDGE_TIE_FRAMES
                ):
                    actor_yields = partner_yields = True
                elif config.relation_mode == "nn" and decider is not None:
                    first_yields = decider(first, second)
                    second_yields = decider(second, first)
                    if first_yields is not None and second_yields is not None:
                        actor_yields, partner_yields = first_yields, second_yields
                if actor_yields:
                    reactor_influencers.setdefault(first, []).append(second)
                if partner_yields:
                    reactor_influencers.setdefault(second, []).append(first)
            else:
                for agent_id, counter_id in (
                    (edge.influencer, edge.reactor),
                    (edge.reactor, edge.influencer),
                ):
                    if records[agent_id].is_vehicle and records[counter_id].is_vehicle:
                        reactor_influencers.setdefault(agent_id, []).append(counter_id)

        # Slow toward a reduced speed first, fall back to a full stop if unavoidable.
        end_targets: Dict[object, float] = {
            reactor_id: max(records[reactor_id].v0 * config.yield_speed_ratio, 0.6)
            for reactor_id in reactor_influencers
        }
        stopped: set = set()
        for _ in range(config.max_resolution_iters):
            changed = False
            poses = {
                agent_id: self._poses(records[agent_id], final_speeds[agent_id])
                for agent_id in records
            }
            for reactor_id, influencers in reactor_influencers.items():
                if reactor_id in stopped:
                    continue
                record = records[reactor_id]
                overlap_step = None
                for influencer_id in influencers:
                    if influencer_id not in records:
                        continue
                    step = self._same_time_overlap(
                        poses[reactor_id], poses[influencer_id], record, records[influencer_id]
                    )
                    if step is not None and (overlap_step is None or step < overlap_step):
                        overlap_step = step
                if overlap_step is None:
                    continue
                push = record.length / 2.0 + config.stop_margin
                arcs = arcs_from_speeds(final_speeds[reactor_id], config.dt)
                distance = max(0.0, arcs[overlap_step] - push)
                yielded.add(reactor_id)
                if (
                    end_targets[reactor_id] <= 0.5
                    or distance <= _MIN_DISTANCE_TO_TRAVEL
                    or record.v0 < 0.1
                ):
                    stopped.add(reactor_id)
                    final_speeds[reactor_id] = deceleration_speeds(
                        record.v0, distance, config.dt, horizon, a_emergency=record.max_decel
                    )
                else:
                    final_speeds[reactor_id] = yield_speeds(
                        record.v0,
                        end_targets[reactor_id],
                        distance,
                        config.dt,
                        horizon,
                        a_emergency=record.max_decel,
                    )
                    end_targets[reactor_id] *= 0.5
                if record.stop_distance is not None:
                    final_speeds[reactor_id] = np.minimum(
                        final_speeds[reactor_id], baseline[reactor_id]
                    )
                changed = True
            if not changed:
                break
        return final_speeds, yielded

    def _apply_traffic_lights(self, records, final_speeds, yielded, frame, map_):
        """Stop free-running vehicles before a red traffic light stop point.

        Args:
            records (Dict): The scene records keyed by agent id.
            final_speeds (Dict): The speed profiles, updated in place.
            yielded (set): The ids of agents already braking for a conflict.
            frame (int): The current frame number. The unit is millisecond (ms).
            map_ (Optional[Map]): The map carrying the traffic light regulations.
        """

        config = self.config
        if not config.respect_traffic_light or map_ is None:
            return
        lights = [reg for reg in map_.regulations.values() if reg.is_traffic_light()]
        if not lights:
            return
        red_states = {"stop", "arrow_stop", "flashing_stop"}
        for agent_id, record in records.items():
            if not record.is_vehicle or record.lane_id is None or agent_id in yielded:
                continue
            for reg in lights:
                lane_ref = (reg.custom_tags or {}).get("lane_id")
                if lane_ref != record.lane_id:
                    continue
                state_record = reg.state_at(frame)
                if not state_record or state_record.get("state") not in red_states:
                    break
                stop_point = state_record.get("stop_point")
                if stop_point is None and reg.position is not None:
                    stop_point = [reg.position.x, reg.position.y]
                if stop_point is None:
                    break
                s_light, _ = polyline_nearest_s(
                    record.path.points, np.asarray(stop_point, dtype=float)
                )
                distance = s_light - record.s0
                if 0.0 < distance < record.v0 * config.horizon_steps * config.dt:
                    speeds = deceleration_speeds(
                        record.v0, distance, config.dt, config.horizon_steps
                    )
                    if record.stop_distance is not None:
                        speeds = np.minimum(speeds, final_speeds[agent_id])
                    final_speeds[agent_id] = speeds
                break

    def _same_time_overlap(
        self,
        poses_a: np.ndarray,
        poses_b: np.ndarray,
        record_a: AgentRecord,
        record_b: AgentRecord,
        margin: float = 0.7,
    ) -> Optional[int]:
        radius_a = 0.5 * margin * np.hypot(record_a.length, record_a.width)
        radius_b = 0.5 * margin * np.hypot(record_b.length, record_b.width)
        circle_limit_sq = float((radius_a + radius_b) ** 2)
        for step in range(len(poses_a)):
            if step >= len(poses_b):
                break
            pose_a = poses_a[step]
            pose_b = poses_b[step]
            if not pose_available(pose_a) or not pose_available(pose_b):
                continue
            dx = float(pose_b[0] - pose_a[0])
            dy = float(pose_b[1] - pose_a[1])
            if dx * dx + dy * dy > circle_limit_sq:
                continue
            body_a = AgentBody(
                float(pose_a[0]),
                float(pose_a[1]),
                float(pose_a[3]),
                record_a.length,
                record_a.width,
            )
            body_b = AgentBody(
                float(pose_b[0]),
                float(pose_b[1]),
                float(pose_b[3]),
                record_b.length,
                record_b.width,
            )
            if check_body_collision(body_a, body_b, margin):
                return step
        return None

    # -- serialization ----------------------------------------------------

    def _to_trajectory(
        self, record: AgentRecord, speeds: np.ndarray, poses: np.ndarray, frame: int
    ) -> Trajectory:
        config = self.config
        trajectory = Trajectory(id_=record.agent_id, fps=1000.0 / config.step_ms, stable_freq=True)
        for step in range(1, config.horizon_steps + 1):
            pose = poses[step]
            speed = float(speeds[step - 1])
            heading = spatial.normalize_angle(float(pose[3]))
            trajectory.add_state(
                State(
                    frame=frame + step * config.step_ms,
                    x=float(pose[0]),
                    y=float(pose[1]),
                    heading=heading,
                    vx=speed * np.cos(heading),
                    vy=speed * np.sin(heading),
                )
            )
        return trajectory

    # -- closed-loop replay ------------------------------------------------

    def rollout(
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
                milliseconds. Defaults to None, which uses the scenario's own first
                observed frame.
            controlled_ids (Optional[Iterable], optional): The exact set of agents
                to plan each cycle. Defaults to None, which grows the set from the
                ego over future body collisions. When given, *ego_id* must be a
                member.
            plan_ego (bool, optional): Whether the model replans the ego.
                Defaults to true; false keeps an externally supplied ego path.
            deferred_ego_trajectory (Optional[Trajectory], optional): An external
                ego path installed after the first relevance scan. This matches
                protocols that decide interactions before committing an ego
                action. Defaults to None.

        Returns:
            The closed-loop outcome with its metrics and final per-index poses.
        """

        return InterSimRolloutRunner(self, self.config).run(
            participants,
            map_,
            ego_id,
            start_frame=start_frame,
            controlled_ids=controlled_ids,
            plan_ego=plan_ego,
            deferred_ego_trajectory=deferred_ego_trajectory,
        )
