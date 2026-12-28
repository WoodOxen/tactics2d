# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for LimSim planning, obstacle safety and trajectory replay."""

import random

import numpy as np
import pytest
from shapely.geometry import LineString, Point

from tactics2d.behavior import LimSimBehaviorModel, LimSimConfig
from tactics2d.behavior.limsim.action import LimSimAction
from tactics2d.behavior.limsim.decision_state import AgentDecisionState
from tactics2d.behavior.limsim.frenet_planner import FrenetTrajectoryPlanner
from tactics2d.behavior.limsim.interaction import trajectory_safety_summary
from tactics2d.behavior.limsim.lane_follower import LaneFollower, is_action_valid
from tactics2d.behavior.limsim.reward import LimSimReward
from tactics2d.behavior.trajectory_rollout import (
    TrajectoryReplayRunner,
    resample_replayed_trajectory,
)
from tactics2d.map.element import Lane, Map, Regulatory, RoadLine
from tactics2d.participant.element import Vehicle
from tactics2d.participant.trajectory import State, Trajectory


def _lane(lane_id, x_left, x_right, y_start, y_end):
    left_side = LineString([(x_left, y_start), (x_left, y_end)])
    right_side = LineString([(x_right, y_start), (x_right, y_end)])
    return Lane(
        id_=lane_id,
        left_side=left_side,
        right_side=right_side,
        custom_tags={
            "centerline": np.array(
                [[(x_left + x_right) / 2.0, y_start], [(x_left + x_right) / 2.0, y_end]]
            )
        },
    )


def _parallel_map():
    map_ = Map(name="parallel")
    map_.add_lane(_lane("A", 0.0, 2.0, 0.0, 80.0))
    map_.add_lane(_lane("B", 2.0, 4.0, 0.0, 80.0))
    return map_


def _vehicle(agent_id, frames, x, y, heading=np.pi / 2, speed=5.0):
    """Build a vehicle moving at ``speed`` along ``heading`` over ``frames``."""
    fps = 1000 / frames.step if isinstance(frames, range) else None
    trajectory = Trajectory(id_=agent_id, fps=fps)
    for frame in frames:
        travelled = speed * (frame - frames[0]) / 1000
        trajectory.add_state(
            State(
                frame=frame,
                x=x + travelled * np.cos(heading),
                y=y + travelled * np.sin(heading),
                heading=heading,
                vx=speed * np.cos(heading),
                vy=speed * np.sin(heading),
            )
        )
    return Vehicle(agent_id, "vehicle", trajectory=trajectory, length=4.5, width=1.8)


@pytest.fixture
def seeded_search():
    """Make search decisions reproducible without affecting subsequent tests."""
    state = random.getstate()
    random.seed(0)
    try:
        yield
    finally:
        random.setstate(state)


@pytest.mark.integration
def test_limsim_rollout_runs(seeded_search):
    """The integrated MCTS implementation completes a CPU rollout."""
    config = LimSimConfig(
        horizon_steps=4,
        dt=0.2,
        decision_resolution=0.4,
        terminal_depth=2,
        mcts_iterations=4,
        interaction_distance=20.0,
        search_single_agent_groups=True,
    )
    map_ = _parallel_map()
    participants = {
        1: _vehicle(1, range(0, 2100, 100), 1.0, 0.0, speed=5.0),
        2: _vehicle(2, range(0, 2100, 100), 3.0, 20.0, speed=3.0),
    }
    model = LimSimBehaviorModel(config)
    route_map = {1: ("A",), 2: ("B",)}

    result = model.rollout(
        participants,
        map_,
        ego_id=1,
        start_frame=1000,
        horizon_ms=1000,
        controlled_ids=[1, 2],
        route_map=route_map,
    )

    assert result.completed_steps == 5
    assert (result.committed_from_ms, result.committed_until_ms) == (1200, 2000)
    assert result.committed_ids == result.requested_ids == [1, 2]
    assert set(result.trajectories) == {1, 2}
    assert result.trajectory.id_ == 1
    assert result.trajectory.last_state.location == pytest.approx(
        result.trajectories[1].last_state.location
    )
    assert all(trajectory.last_frame == 2000 for trajectory in result.trajectories.values())


@pytest.mark.integration
def test_plan_excludes_explicit_background_from_controlled_vehicles():
    """Test that explicit background vehicles are never also controlled."""
    participants = {1: _vehicle(1, [0], 1.0, 5.0), 2: _vehicle(2, [0], 1.0, 15.0)}
    model = LimSimBehaviorModel(LimSimConfig(horizon_steps=2))
    result = model.plan(
        participants, _parallel_map(), frame=0, route_map={}, background_agent_ids=[2]
    )
    assert result.background_agent_ids == [2]
    assert set(result.trajectories) == {1}


@pytest.mark.integration
@pytest.mark.parametrize("search", [False, True])
def test_background_collision_cannot_mask_an_ego_conflict(search, seeded_search):
    """The ego must brake for its leader even when two other obstacles collide."""
    config = LimSimConfig(
        horizon_steps=20,
        decision_resolution=2.0,
        terminal_depth=1,
        mcts_iterations=8,
        search_single_agent_groups=search,
    )
    participants = {
        1: _vehicle(1, [0, 100], 1.0, 5.0, speed=6.0),
        2: _vehicle(2, [0, 100], 1.0, 21.0, speed=0.0),
        # The background lane follower predicts a collision in lane B at 2 s.
        3: _vehicle(3, [0, 100], 3.0, 40.0, speed=10.0),
        4: _vehicle(4, [0, 100], 3.0, 60.0, speed=0.0),
    }
    result = LimSimBehaviorModel(config).rollout(
        participants, _parallel_map(), ego_id=1, start_frame=0, horizon_ms=100, route_map={}
    )

    # Maintaining 6 m/s would leave only 4 m between the two 4.5 m vehicles.
    assert result.plans[0][-1][2] + 4.5 < 21.0


@pytest.mark.integration
@pytest.mark.parametrize("recording_step_ms", [100, 50])
def test_rollout_brakes_for_a_leader_only_across_short_recording_gaps(recording_step_ms):
    """A recent observation should affect the ego plan even on a resampled time grid."""
    config = LimSimConfig(horizon_steps=20, decision_resolution=2.0, terminal_depth=1)

    def ego_position(leader_frames):
        participants = {
            1: _vehicle(1, range(0, 1500, recording_step_ms), 1.0, 0.0, speed=6.0),
            2: _vehicle(2, leader_frames, 1.0, 13.0, speed=3.0),
        }
        result = LimSimBehaviorModel(config).rollout(
            participants,
            _parallel_map(),
            ego_id=1,
            start_frame=1000,
            horizon_ms=200,
            controlled_ids=[1],
            route_map={},
        )
        assert set(result.trajectories) == {1}
        assert participants[2].trajectory.frames == leader_frames
        assert participants[1].trajectory.get_state(1200).y == pytest.approx(7.2)
        return result.trajectory.get_state(1200).y

    # At the 1100 ms replan, the slower leader should make the ego brake.
    observed = ego_position([0, 1000, 1100])
    absent = ego_position([0, 1000])
    assert observed < absent
    assert ego_position([0, 1000, 1099, 1199]) == pytest.approx(observed)
    assert ego_position([0, 1000, 1401]) == pytest.approx(absent)


@pytest.mark.integration
def test_missing_controlled_prediction_fails_with_agent_and_time():
    """An off-map controlled vehicle has no lane-matched prediction."""
    participants = {
        1: _vehicle(1, range(0, 1500, 100), 1.0, 0.0),
        2: _vehicle(2, range(0, 1500, 100), 100.0, 20.0),
    }
    model = LimSimBehaviorModel(LimSimConfig(horizon_steps=2))

    with pytest.raises(ValueError, match=r"controlled agent 2 at 1000 ms"):
        model.rollout(
            participants,
            _parallel_map(),
            ego_id=1,
            start_frame=1000,
            horizon_ms=200,
            controlled_ids=[1, 2],
            route_map={},
        )
    assert participants[1].trajectory.last_frame == 1400
    assert participants[2].trajectory.last_frame == 1400


@pytest.mark.integration
def test_replay_rejects_incomplete_interval_before_any_commit():
    """Test that a missing intermediate prediction cannot advance the other agent."""
    participants = {i: _vehicle(i, range(0, 1500, 100), i, 0.0) for i in (1, 2)}
    working = {}

    def predict(scene, current, controlled, context):
        working.update(scene)
        return {
            1: _vehicle(1, [1100, 1200], 1.0, 0.0).trajectory,
            2: _vehicle(2, [1200], 2.0, 0.0).trajectory,
        }

    runner = TrajectoryReplayRunner(step_ms=100, horizon_ms=200, commit_steps=2)
    with pytest.raises(ValueError, match=r"controlled agent 2 at 1000 ms: .*1100"):
        runner.run(participants, 1, predict, controlled_ids=[1, 2])
    assert working[1].trajectory.last_frame == 1000
    assert participants[1].trajectory.last_frame == 1400


@pytest.mark.smoke
def test_replay_does_not_extrapolate_beyond_submitted_samples():
    """Test that resampling never extends a stopped prediction."""
    original = State(frame=1000, x=0, y=0, heading=0)
    replay = resample_replayed_trajectory(
        1, {1000: original}, True, 10, [1000], [1100, 1200, 1300], [(1100, 1, 0)]
    )
    assert replay.frames == [1000, 1100]


@pytest.mark.integration
def test_preparation_failure_restores_caller_trajectory():
    """Test that a route preparation error leaves the source trajectory intact."""
    participants = {1: _vehicle(1, range(0, 1500, 100), 1.0, 0.0)}

    def fail(scene, take_over, controlled):
        assert scene[1].trajectory.last_frame == take_over
        assert participants[1].trajectory.last_frame == 1400
        raise ValueError("route unavailable")

    runner = TrajectoryReplayRunner(step_ms=100, horizon_ms=200)
    with pytest.raises(ValueError, match="route unavailable"):
        runner.run(participants, 1, lambda *args: {}, frame_ms=1000, prepare=fail)
    assert participants[1].trajectory.last_frame == 1400


def test_obstacle_prefixes_preserve_first_collision_and_closing_penalties():
    """Test that incremental summaries match independent prefixes through a collision."""
    rear = AgentDecisionState(1, 0.0, 0.0, 0.0, 6.0, lane_id="A")
    front = AgentDecisionState(2, 8.0, 0.0, 0.0, 2.0, lane_id="A")
    obstacles = [
        [rear.with_updates(x=x, route_progress=x) for x in (0.0, 1.0, 5.0, 6.0)],
        [front.with_updates(route_progress=8.0)] * 4,
    ]
    prepared = LimSimReward.prepare_obstacles(obstacles)
    for length in range(1, 5):
        expected = trajectory_safety_summary([track[:length] for track in obstacles])
        assert prepared.summary(length) == expected
    collision, distance, closing = prepared.summary(2)
    assert collision is None
    assert distance == pytest.approx(7.0)
    # At 4 m/s closing speed the gaps fall 2.8 m and 3.8 m short of the safe gap.
    assert closing == pytest.approx(4 * (2.8 + 3.8))
    assert prepared.summary(3)[0][0] == 2
    assert prepared.summary(3) == prepared.summary(4)


@pytest.mark.integration
def test_prepared_obstacle_reward_matches_direct_evaluation():
    """Test that prepared obstacles preserve direct reward evaluation."""
    config = LimSimConfig(terminal_depth=3)
    reward = LimSimReward(config)
    agents = [AgentDecisionState(agent_id=1, x=0.0, y=0.0, heading=0.0, speed=5.0, lane_id="A")]
    trajectories = {
        1: [
            agents[0].with_updates(x=float(step), route_progress=float(step))
            for step in range(1, 4)
        ]
    }
    # Only the two vehicles in lane B approach each other, isolating the cached penalty.
    rear = AgentDecisionState(2, 0.0, 10.0, 0.0, 5.0, lane_id="B")
    front = AgentDecisionState(3, 8.0, 10.0, 0.0, 3.0, lane_id="B")
    obstacles = [
        [rear.with_updates(x=x, route_progress=x) for x in (1.0, 2.0, 3.0)],
        [front.with_updates(x=x, route_progress=x) for x in (8.6, 9.2, 9.8)],
    ]

    unobstructed = reward.evaluate(agents, trajectories)
    direct = reward.evaluate(agents, trajectories, obstacles)
    prepared = reward.evaluate(
        agents, trajectories, obstacles, obstacle_safety=reward.prepare_obstacles(obstacles)
    )

    assert 0.0 < direct < unobstructed
    assert prepared == pytest.approx(direct)


def test_replayed_trajectory_interpolates_from_takeover_state():
    """Test interpolation between takeover and the first prediction."""
    participant = _vehicle(1, (1000, 1100), 0.0, 0.0)
    states = {
        frame: participant.trajectory.get_state(frame) for frame in participant.trajectory.frames
    }
    replayed = resample_replayed_trajectory(
        1, states, None, 10, [1000], [1099], [(1100, 10.0, 0.0)]
    )
    assert replayed.has_state(1099)
    assert replayed.get_state(1099).x == pytest.approx(9.9)


def test_replayed_trajectory_preserves_predicted_heading_at_low_speed():
    """Test that slow motion does not override a predicted heading."""
    participant = _vehicle(1, [1000, 1100, 1200], 0.0, 0.0, heading=-1.61, speed=0.0)
    states = dict(participant.trajectory.history_states)
    replayed = resample_replayed_trajectory(
        1,
        states,
        None,
        10,
        [1000],
        [1100, 1200],
        [(1100, 0.0, -0.01), (1200, -0.12, -0.02)],
        sample_headings=[-1.61, -1.60],
    )
    assert replayed.get_state(1100).heading == pytest.approx(-1.61)
    assert replayed.get_state(1200).heading == pytest.approx(-1.60)


def test_replayed_trajectory_interpolates_heading_across_angle_wrap():
    """Test shortest-arc interpolation across the angle discontinuity."""
    participant = _vehicle(1, [1000, 1100, 1200], 0.0, 0.0, heading=3.13, speed=0.0)
    states = dict(participant.trajectory.history_states)
    replayed = resample_replayed_trajectory(
        1, states, None, 10, [1000], [1050, 1100], [(1100, 0.0, 0.0)], sample_headings=[-3.13]
    )
    assert abs(replayed.get_state(1050).heading) == pytest.approx(np.pi, abs=0.001)
    assert replayed.get_state(1100).heading == pytest.approx(-3.13)


def test_limsim_matching_filters_before_route_preference():
    map_ = _parallel_map()
    map_.lanes["B"].subtype = "bus_lane"
    vehicle = _vehicle(1, [0], 2, 10)
    participants = {1: vehicle}
    hint = {1: ("B",)}
    legacy = LimSimBehaviorModel().scene_builder
    restricted = LimSimBehaviorModel(LimSimConfig(respect_lane_access=True)).scene_builder

    assert legacy.build(participants, map_, 0, route_map=hint)[1].lane_id == "B"
    car = restricted.build(participants, map_, 0, route_map=hint)[1]
    assert (car.routing_participant, car.lane_id, car.route_lane_ids) == ("car", "A", ("A",))
    vehicle.type_ = "bus"
    bus = restricted.build(participants, map_, 0, route_map=hint)[1]
    assert (bus.routing_participant, bus.lane_id) == ("bus", "B")


def test_limsim_holds_blocked_vehicle_without_taking_over_off_map_vehicle():
    map_ = _parallel_map()
    map_.lanes["A"].subtype = "bicycle_lane"
    participants = {1: _vehicle(1, [0], 1, 10), 2: _vehicle(2, [0], 50, 10)}
    model = LimSimBehaviorModel(LimSimConfig(respect_lane_access=True, horizon_steps=5))
    predicted = model.predict(participants, map_, 0)

    assert set(predicted) == {1}
    assert predicted[1].last_state.location == pytest.approx((1, 10))
    assert predicted[1].last_state.speed == pytest.approx(0.0)
    assert model.predict(participants, None, 0)[1].last_state.y > 10


def test_frenet_brakes_to_the_red_light_buffer_and_passes_on_green():
    map_ = _parallel_map()
    states = [{"time_ms": 0, "state": "red"}, {"time_ms": 5000, "state": "green"}]
    map_.add_regulatory(
        Regulatory(
            "light",
            subtype="traffic_light",
            position=(1, 12),
            custom_tags={"lane_id": "A", "states": states},
        )
    )
    agent = AgentDecisionState(1, 1, 1, np.pi / 2, 4, lane_id="A")
    config = LimSimConfig(dt=0.2, horizon_steps=20, frenet_stop_distance_buffer=3)
    planner = FrenetTrajectoryPlanner(config)
    red = planner.plan(agent, LimSimAction.KS, map_, time_ms=0)
    green = planner.plan(agent, LimSimAction.KS, map_, time_ms=5000)

    # Stopping from 4 m/s in 8 m requires 1 m/s² of deceleration over 4 s.
    assert (red[9].y, red[9].speed) == pytest.approx((7, 2))
    assert (red[-1].y, red[-1].speed) == pytest.approx((9, 0))
    assert (green[-1].y, green[-1].speed) == pytest.approx((17, 4))


def test_frenet_stops_at_the_nearest_sign_ahead():
    map_ = _parallel_map()
    for sign, position in (("far", Point(1, 20)), ("behind", (1, 3)), ("near", (1, 16))):
        map_.add_regulatory(
            Regulatory(sign, subtype="stop_sign", position=position, custom_tags={"lane_id": "A"})
        )
    agent = AgentDecisionState(1, 1, 5, np.pi / 2, 4, lane_id="A")
    config = LimSimConfig(dt=0.2, horizon_steps=20, frenet_stop_distance_buffer=3)
    states = FrenetTrajectoryPlanner(config).plan(agent, LimSimAction.KS, map_)

    # The sign at 3 m is behind the vehicle. Stop 3 m short of the one at 16 m.
    assert (states[-1].y, states[-1].speed) == pytest.approx((13, 0))


def test_frenet_keeps_a_stopped_obstacle_after_its_prediction_ends():
    map_ = _parallel_map()
    agent = AgentDecisionState(1, 1, 1, np.pi / 2, 4, lane_id="A")
    stopped = AgentDecisionState(2, 1, 10, np.pi / 2, 0, lane_id="A")
    config = LimSimConfig(dt=0.2, horizon_steps=15)
    planner = FrenetTrajectoryPlanner(config)
    clear = planner.plan(agent, LimSimAction.KS, map_)
    blocked = planner.plan(agent, LimSimAction.KS, map_, [[stopped]])

    assert clear[0].footprint.disjoint(stopped.footprint)
    assert any(state.footprint.intersects(stopped.footprint) for state in clear[1:])
    assert len(blocked) == config.horizon_steps
    assert all(state.footprint.disjoint(stopped.footprint) for state in blocked)
    assert blocked[-1].speed == pytest.approx(0)


def test_frenet_yields_to_cross_traffic_inside_the_conflict_window():
    map_ = _parallel_map()
    map_.add_lane(Lane("C", centerline=LineString([(-30, 18), (30, 18)])))
    agent = AgentDecisionState(1, 1, 0, np.pi / 2, 6, lane_id="A")
    config = LimSimConfig(
        dt=0.2,
        horizon_steps=20,
        frenet_target_speed_offsets=(-3, 0),
        frenet_junction_conflict_time_window=1.5,
    )
    planner = FrenetTrajectoryPlanner(config)

    def crossing(arrival_s):
        return [
            AgentDecisionState(2, 1 + 6 * (step * config.dt - arrival_s), 18, 0, 6, lane_id="C")
            for step in range(1, config.horizon_steps + 1)
        ]

    # At 6 m/s the ego reaches the intersection at 3 s. Both vehicles clear it
    # without contact, but only the second crossing is within the 1.5 s window.
    clear = planner.plan(agent, LimSimAction.KS, map_, [crossing(1.0)])
    near = crossing(1.8)
    yielding = planner.plan(agent, LimSimAction.KS, map_, [near])
    assert clear[-1].speed == pytest.approx(6)
    assert all(not a.footprint.intersects(b.footprint) for a, b in zip(clear, near))
    assert yielding[-1].speed == pytest.approx(3)


@pytest.fixture(params=["follower", "frenet"])
def plan_limsim(request):
    config = LimSimConfig(respect_lane_access=True, horizon_steps=30)
    if request.param == "follower":
        return LaneFollower(config).rollout
    return FrenetTrajectoryPlanner(config).plan


def test_limsim_replans_from_the_last_valid_lane_of_a_hint(plan_limsim):
    map_ = Map()
    for lane_id, start, end in [("A", 0, 5), ("B", 5, 10), ("bus", 10, 40), ("C", 10, 40)]:
        map_.add_lane(_lane(lane_id, 0, 2, start, end))
    map_.lanes["A"].successors.add("B")
    map_.lanes["B"].successors.update(["bus", "C"])
    map_.lanes["bus"].subtype = "bus_lane"
    agent = AgentDecisionState(1, 1, 1, np.pi / 2, 5, lane_id="A", route_lane_ids=("A", "B", "bus"))

    states = plan_limsim(agent, LimSimAction.KS, map_)

    assert states[-1].route_lane_ids == ("A", "B", "C")
    assert states[-1].lane_id == "C"


@pytest.mark.parametrize("hint", [(), ("A", "B", "D")])
def test_limsim_uses_legal_successor_before_extending_route(plan_limsim, hint):
    map_ = Map()
    for lane_id, start, end in [("A", 0, 10), ("B", 10, 30), ("C", 10, 80), ("D", 30, 60)]:
        map_.add_lane(_lane(lane_id, 0, 2, start, end))
    map_.lanes["A"].successors.update(["B", "C"])
    map_.lanes["B"].subtype = "bicycle_lane"
    map_.lanes["B"].successors.add("D")
    agent = AgentDecisionState(1, 1, 8, np.pi / 2, 5, lane_id="A", route_lane_ids=hint)

    states = plan_limsim(agent, LimSimAction.KS, map_)

    assert states[-1].lane_id == "C"
    assert states[-1].route_lane_ids == ("A", "C")
    assert states[-1].y > 10
    assert map_.lanes["A"].successors == {"B", "C"}


def test_limsim_stops_at_denied_successor_and_holds_on_failed_projection(plan_limsim):
    map_ = Map()
    map_.add_lane(_lane("A", 0, 2, 0, 15))
    map_.add_lane(_lane("B", 0, 2, 15, 45))
    map_.lanes["A"].successors.add("B")
    map_.lanes["B"].subtype = "walkway"
    agent = AgentDecisionState(1, 1, 10, np.pi / 2, 5, lane_id="A", route_lane_ids=("A", "B"))

    states = plan_limsim(agent, LimSimAction.KS, map_)
    assert all(state.y + agent.length / 2 <= 15 for state in states)
    assert states[-1].speed == pytest.approx(0.0)
    assert states[-1].y > agent.y
    blocked = agent.with_updates(y=20, lane_id="B")
    assert plan_limsim(blocked, LimSimAction.KS, map_)[-1].location == blocked.location


def test_limsim_uses_lane_local_marking_and_nearest_legal_neighbor(plan_limsim):
    map_ = Map()
    map_.add_lane(_lane("A", 0, 2, 0, 10))
    map_.add_lane(_lane("B", 0, 2, 10, 90))
    map_.add_lane(_lane("C", 2, 4, 10, 90))
    map_.add_lane(_lane("D", 2, 4, 70, 90))
    map_.add_lane(_lane("E", 2, 4, 10, 70))
    map_.lanes["A"].successors.add("B")
    map_.lanes["B"].right_neighbors.update(["C", "D", "E"])
    map_.lanes["C"].subtype = "bus_lane"
    map_.add_roadline(RoadLine("line", LineString([(2, 10), (2, 16)]), subtype="solid"))
    segment = {"roadline_id": "line", "start_s": 0, "end_s": 6}
    map_.lanes["B"].custom_tags["boundary_segments"] = {"right": [segment]}
    agent = AgentDecisionState(1, 1, 8, np.pi / 2, 5, lane_id="A")

    approach = plan_limsim(agent, LimSimAction.KS, map_)
    early, late = approach[9], approach[-1]
    assert early.lane_id == "B" and early.route_progress > 10
    assert not is_action_valid(early, LimSimAction.LCR, map_)
    assert plan_limsim(early, LimSimAction.LCR, map_)[-1].x == pytest.approx(1)
    assert is_action_valid(late, LimSimAction.LCR, map_)
    changed = plan_limsim(late, LimSimAction.LCR, map_)
    assert changed[-1].lane_id == "E"
    assert changed[-1].x == pytest.approx(3.0, abs=0.31)
