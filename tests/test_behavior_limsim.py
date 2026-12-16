# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for the LimSim behavior model (public API only)."""

import random
from types import SimpleNamespace

import numpy as np
import pytest
from shapely.geometry import LineString

from tactics2d.behavior import LimSimBehaviorModel, LimSimConfig
from tactics2d.behavior.limsim.decision_state import AgentDecisionState
from tactics2d.behavior.limsim.interaction import trajectory_safety_summary
from tactics2d.behavior.limsim.reward import LimSimReward
from tactics2d.behavior.trajectory_rollout import (
    TrajectoryReplayRunner,
    resample_replayed_trajectory,
)
from tactics2d.map.element import Lane, Map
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
    trajectory = Trajectory(id_=agent_id, fps=10, stable_freq=True)
    for index, frame in enumerate(frames):
        travelled = speed * 0.1 * index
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


@pytest.mark.integration
def test_limsim_rollout_runs():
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

    assert result.cycles == result.completed_steps == 5
    assert (result.committed_from_ms, result.committed_until_ms) == (1200, 2000)
    assert result.committed_ids == result.requested_ids == [1, 2]
    assert isinstance(result.trajectory, Trajectory)
    assert set(result.trajectories) == {1, 2}
    assert result.trajectory is result.trajectories[1]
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
def test_background_collision_cannot_mask_an_ego_conflict(search):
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
    rng = random.getstate()
    try:
        random.seed(0)
        result = LimSimBehaviorModel(config).rollout(
            participants, _parallel_map(), ego_id=1, start_frame=0, horizon_ms=100, route_map={}
        )
    finally:
        random.setstate(rng)

    # Maintaining 6 m/s would leave only 4 m between the two 4.5 m vehicles.
    assert result.plans[0][-1][2] + 4.5 < 21.0


@pytest.mark.integration
def test_rollout_passes_uncontrolled_vehicles_as_background():
    """Test background alignment without modifying the original recording."""
    participants = {
        1: _vehicle(1, range(0, 1500, 100), 1.0, 0.0),
        2: _vehicle(2, [*range(0, 1100, 100), 1099, 1199, 1299, 1399], 1.0, 20.0),
    }
    seen = []
    model = LimSimBehaviorModel(LimSimConfig(horizon_steps=2))

    def plan(participants, map_, frame, route_map, agent_ids, background_agent_ids):
        seen.append(
            (
                frame,
                list(agent_ids),
                list(background_agent_ids),
                participants[2].trajectory.get_state(frame).y,
            )
        )
        trajectory = Trajectory(id_=1, fps=10, stable_freq=True)
        current = participants[1].trajectory.get_state(frame)
        trajectory.add_state(
            State(frame=frame + 100, x=current.x, y=current.y + 0.5, heading=current.heading)
        )
        return SimpleNamespace(trajectories={1: trajectory})

    model.plan = plan
    model.rollout(
        participants,
        None,
        ego_id=1,
        start_frame=1000,
        horizon_ms=200,
        controlled_ids=[1],
        route_map={},
    )
    assert [item[0] for item in seen] == [1000, 1100]
    assert all(item[1] == [1] and item[2] == [2] for item in seen)
    assert seen[1][3] > seen[0][3]
    assert not participants[2].trajectory.has_state(1100)


@pytest.mark.integration
def test_missing_controlled_prediction_fails_with_agent_and_time():
    """Test reporting a missing controlled agent without changing either track."""
    participants = {
        1: _vehicle(1, range(0, 1500, 100), 1.0, 0.0),
        2: _vehicle(2, range(0, 1500, 100), 3.0, 20.0),
    }
    model = LimSimBehaviorModel(LimSimConfig(horizon_steps=2))

    def plan(participants, map_, frame, route_map, agent_ids, background_agent_ids):
        trajectory = Trajectory(id_=1, fps=10, stable_freq=True)
        trajectory.add_state(State(frame=frame + 100, x=1.0, y=6.0, heading=np.pi / 2))
        return SimpleNamespace(trajectories={1: trajectory})

    model.plan = plan
    with pytest.raises(ValueError, match=r"controlled agent 2 at 1000 ms"):
        model.rollout(
            participants,
            None,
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


@pytest.mark.integration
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


@pytest.mark.integration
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
    assert prepared.summary(2)[0] is None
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
    obstacles = [
        [
            AgentDecisionState(
                agent_id=agent_id,
                x=float(step),
                y=y,
                heading=0.0,
                speed=3.0,
                lane_id=lane_id,
                route_progress=float(step),
            )
            for step in range(1, 4)
        ]
        for agent_id, y, lane_id in ((2, 10.0, "B"), (3, 20.0, "C"))
    ]

    direct = reward.evaluate(agents, trajectories, obstacles)
    prepared = reward.evaluate(
        agents, trajectories, obstacles, obstacle_safety=reward.prepare_obstacles(obstacles)
    )

    assert prepared == pytest.approx(direct)


@pytest.mark.integration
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


@pytest.mark.integration
@pytest.mark.parametrize("recording_step_ms", [100, 50])
def test_background_alignment_does_not_fill_long_gaps(recording_step_ms):
    """Test gaps against the original log even when the scene is resampled."""
    participants = {
        1: _vehicle(1, range(0, 1500, recording_step_ms), 1.0, 0.0),
        2: _vehicle(2, [0, 1000, 1401], 1.0, 20.0),
    }
    seen = []
    model = LimSimBehaviorModel(LimSimConfig(horizon_steps=2))

    def plan(participants, map_, frame, route_map, agent_ids, background_agent_ids):
        seen.append(participants[2].trajectory.has_state(frame))
        current = participants[1].trajectory.get_state(frame)
        trajectory = Trajectory(id_=1, fps=10, stable_freq=True)
        trajectory.add_state(
            State(frame=frame + 100, x=current.x, y=current.y + 0.5, heading=current.heading)
        )
        return SimpleNamespace(trajectories={1: trajectory})

    model.plan = plan
    model.rollout(
        participants,
        None,
        ego_id=1,
        start_frame=1000,
        horizon_ms=200,
        controlled_ids=[1],
        route_map={},
    )
    assert seen == [True, False]


@pytest.mark.integration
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


@pytest.mark.integration
def test_replayed_trajectory_interpolates_heading_across_angle_wrap():
    """Test shortest-arc interpolation across the angle discontinuity."""
    participant = _vehicle(1, [1000, 1100, 1200], 0.0, 0.0, heading=3.13, speed=0.0)
    states = dict(participant.trajectory.history_states)
    replayed = resample_replayed_trajectory(
        1, states, None, 10, [1000], [1050, 1100], [(1100, 0.0, 0.0)], sample_headings=[-3.13]
    )
    assert abs(replayed.get_state(1050).heading) == pytest.approx(np.pi, abs=0.001)
    assert replayed.get_state(1100).heading == pytest.approx(-3.13)
