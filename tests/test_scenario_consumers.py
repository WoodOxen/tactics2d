# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Exercise model, traffic, browser and Gymnasium scenario consumers."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from gymnasium.error import InvalidAction, ResetNeeded
from shapely.geometry import LineString, box

from tactics2d.behavior import LimSimBehaviorModel, LimSimConfig
from tactics2d.display.renderers.web import FrontendRenderer
from tactics2d.envs import ScenarioEnv
from tactics2d.map.element import Area, Lane, Map
from tactics2d.participant.element import Obstacle, Vehicle
from tactics2d.participant.trajectory import State, Trajectory
from tactics2d.scenario import Scenario, ScenarioBuilder
from tactics2d.traffic import ScenarioReplay, ScenarioStatus, TrafficStatus


@pytest.fixture
def recording(tmp_path):
    """A loaded scene with a typed ID pair and an intermittent background vehicle."""
    m = Map()
    m.add_lane(Lane("a", LineString([(0, 2), (80, 2)]), LineString([(0, -2), (80, -2)])))
    participants = {}
    for key, times in [(0, range(1000, 3100, 100)), ("0", [1100, 1200])]:
        tr = Trajectory(key, fps=10)
        for t in times:
            tr.add_state(State(t, x=t / 1000, y=0 if key == 0 else 10, heading=0, vx=1, vy=0))
        participants[key] = Vehicle(key, trajectory=tr, length=4, width=2)
    s = ScenarioBuilder(participants, m).build(
        start_time_ms=1000, duration_s=2.1, fps=10, ego_id=0, target_ids=[0]
    )
    path = tmp_path / "input.tactics"
    s.save(path)
    return Scenario.load(path)


@pytest.mark.integration
def test_behavior_interfaces_use_native_sample(recording):
    model = LimSimBehaviorModel(LimSimConfig(horizon_steps=4, dt=0.2, mcts_iterations=4))
    route = {0: ("a",)}
    predictions = model.predict_scenario(recording, 2000, route_map=route)
    assert list(predictions) == [0]
    assert predictions[0].last_frame > 2000
    original = list(recording.ego.trajectory.frames)
    result = model.rollout_scenario(recording, start_frame=2000, horizon_ms=1000, route_map=route)
    assert result.ego_id == 0
    assert result.completed_steps == 5
    assert result.committed_until_ms == 3000
    assert recording.ego.trajectory.frames == original
    with pytest.raises(ValueError, match="grid"):
        model.predict_scenario(recording, 2010)
    with pytest.raises(ValueError, match="window"):
        model.rollout_scenario(recording, start_frame=3100)
    recording.set_ego(None)
    with pytest.raises(ValueError, match="ego"):
        model.rollout_scenario(recording)


@pytest.mark.integration
def test_intersim_honors_one_shot_agent_ids(recording):
    pytest.importorskip("torch", reason="InterSim requires torch.")
    from tactics2d.behavior import InterSimBehaviorModel

    model = InterSimBehaviorModel()
    assert list(model.predict_scenario(recording, 1100, agent_ids=iter(["0"]))) == ["0"]
    both = model.predict_scenario(recording, 1100, agent_ids=iter(["0", 0]))
    assert list(both) == ["0", 0]


def test_native_replay_isolates_history_and_observations(recording):
    replay = ScenarioReplay(recording)
    assert replay.frame == 1000 and replay.map_ is recording.map_
    assert list(replay.get_observation()) == [0]
    assert replay.agent.trajectory.frames == [1000]
    with pytest.raises(ValueError, match="1100"):
        replay.update(State(1200))
    with pytest.raises(ValueError, match="State"):
        replay.update(SimpleNamespace(frame=1100))
    assert replay.frame == 1000
    action = State(1100, x=42)
    obs = replay.update(action)
    assert list(obs) == [0, "0"] == replay.get_active_participants(1100)
    action.x = obs[0].x = -1
    assert replay.agent.current_state.x == 42
    assert recording.ego.get_state(1100).x == pytest.approx(1.1)
    replay.reset(start_time_ms=2900)
    assert replay.agent.trajectory.frames == [2900]
    assert replay.update()[0].x == pytest.approx(3.0)
    assert replay.check_status() == (ScenarioStatus.COMPLETED, TrafficStatus.UNKNOWN)
    with pytest.raises(RuntimeError, match="complete"):
        replay.update()
    assert replay.reset()[0].x == pytest.approx(1)
    recording.set_ego(None)
    replay = ScenarioReplay(recording)
    with pytest.raises(ValueError, match="ego"):
        replay.update(State(1100))
    assert list(replay.update()) == [0, "0"]


@pytest.fixture
def browser_clip():
    road = Map()
    road.add_area(Area("road", box(-15, -20, 15, 20), subtype="road"))
    ego = Vehicle("ego", type_="car")
    target = Vehicle("target", length=4, width=2)
    for i, t in enumerate((800, 840, 880)):
        ego.add_state(State(t, x=1, y=i, heading=np.pi / 2))
        if i != 1:
            target.add_state(State(t, x=3 + i, y=4, heading=0, vx=25, vy=0))
    participants = {"ego": ego, "target": target}
    return Scenario(
        "clip", participants, road, (800, 920), fps=25, ego_id="ego", target_ids=["target"]
    )


def test_browser_views_share_geometry_and_keep_ids_on_seek(browser_clip):
    rows = list(FrontendRenderer.iter_scenario_frames(browser_clip))
    (seek,) = FrontendRenderer.iter_scenario_frames(browser_clip, frame=2, overview_range=52)
    rows, seek = json.loads(json.dumps([rows, seek], allow_nan=False))
    assert [r["time"] for r in rows] == [0, 0.04, 0.08]
    for i, row in enumerate(rows):
        fixed, follow = row["payload"]["sensors"]
        assert fixed["frame"] == follow["frame"] == row["frame_id"] == i
        assert fixed["participant_data"] == follow["participant_data"]
        assert ("map_data" in fixed) == ("map_data" in follow) == (i == 0)
        assert fixed["position"] == [1, 1]
        assert follow["position"] == pytest.approx([1, 10 + i])
        assert follow["yaw"] == pytest.approx(0)

    first, gap, last = (r["payload"]["sensors"][0]["participant_data"] for r in rows)
    ego, _, target, arrow = first["participants"]
    assert np.ptp(ego["geometry"], axis=0) == pytest.approx((4.5, 1.9))
    assert ego["source_id"] == "ego" and ego["color"] == "vehicle"
    assert target["source_id"] == "target" and target["color"] == "yellow"
    assert target["velocity"] == [25, 0]
    assert arrow["type"] == "heading_arrow"
    target_ids = {target["id"], arrow["id"]}
    assert set(gap["participant_id_to_remove"]) == target_ids
    assert set(last["participant_id_to_create"]) == target_ids
    actor = browser_clip.ego
    assert actor.geometry is None and actor.length is None and actor.width is None

    overview, follow = seek["payload"]["sensors"]
    assert overview["position"] == [1, 2] and overview["perception_range"] == 52
    assert overview["map_data"]["road_elements"] == follow["map_data"]["road_elements"]
    assert overview["map_data"]["road_elements"]
    assert overview["participant_data"]["participants"] == last["participants"]


@pytest.mark.parametrize(
    "ego_id, frame, error",
    [("ego", -1, "frame"), ("ego", 3, "frame"), ("target", None, "840 ms"), (None, None, "ego")],
)
def test_recording_refuses_invalid_frames_or_missing_poses(browser_clip, ego_id, frame, error):
    browser_clip.set_ego(ego_id)
    with pytest.raises(ValueError, match=error):
        list(FrontendRenderer.iter_scenario_frames(browser_clip, frame=frame))


@pytest.mark.env
def test_replay_uses_static_lifetime_across_gaps_and_resets(recording, tmp_path):
    wall = Obstacle("wall", static_time_range=(1000, 1200))
    wall.add_state(State(1000, x=3, y=4))
    recording.participants["wall"] = wall
    assert "'wall' present on 3/21 frames" in recording.validate()
    path = tmp_path / "static.tactics"
    recording.save(path)
    sample = Scenario.load(path)
    replay = ScenarioReplay(sample)
    assert replay.update()["wall"].frame == 1100
    assert replay.reset(start_time_ms=1200)["wall"].location == (3, 4)
    assert "wall" not in replay.update()
    assert sample.participants["wall"].trajectory.frames == [1000]

    env = ScenarioEnv(sample)
    _, info = env.reset()
    index = info["participant_ids"].index("wall")
    coast = np.zeros(2, dtype=np.float32)
    assert [env.step(coast)[0]["active"][index] for _ in range(3)] == [1, 1, 0]
    env.close()


def test_static_observation_must_belong_to_lifetime(recording):
    wall = Obstacle("wall", static_time_range=(1000, 3000))
    wall.add_state(State(1000, x=3, y=1))
    recording.participants["wall"] = wall
    assert not any("wall" in warning for warning in recording.validate())
    wall.static_time_range = (1100, 3000)
    with pytest.raises(ValueError, match="static lifetime"):
        recording.validate()


@pytest.mark.env
def test_vehicle_control_and_background_replay(recording):
    env = ScenarioEnv(recording, render_mode="rgb_array")
    zero = np.zeros(2, dtype=np.float32)
    with pytest.raises(ResetNeeded):
        env.step(zero)
    obs, info = env.reset(seed=342)
    assert info["participant_ids"] == (0, "0")
    assert obs["active"].tolist() == [1, 0]
    with pytest.raises(InvalidAction):
        env.step(np.array([2, 0], np.float32))
    obs, reward, done, truncated, info = env.step(zero)
    assert obs["active"].tolist() == [1, 1]
    assert obs["positions"][1] == pytest.approx((1.1, 10))
    assert reward == pytest.approx(0, abs=1e-10)
    assert not done and not truncated
    obs, reward, _, _, info = env.step(np.array([0, 1], np.float32))
    assert obs["ego"][0] > recording.ego.get_state(1200).x
    assert reward < 0 and reward == -info["position_error_m"]
    assert env.render().shape[-1] == 3
    for _ in range(18):
        obs, _, done, truncated, info = env.step(zero)
        assert env.observation_space.contains(obs)
    assert done and not truncated and info["frame"] == 3000
    assert obs["active"].tolist() == [1, 0]
    with pytest.raises(ResetNeeded):
        env.step(zero)
    assert env.reset()[0]["ego"].tolist() == pytest.approx([1, 0, 0, 1])
    env.close()


@pytest.mark.env
def test_scenario_env_coasts_across_missing_30hz_frame():
    agent = Vehicle("AV", length=4, width=2)
    for t in (33, 100):
        agent.add_state(State(t, x=t / 1000, speed=1))
    scene = ScenarioBuilder({"AV": agent}, time_range=(0, 166)).build(
        start_time_ms=0, duration_s=0.2, fps=30, ego_id="AV", max_gap_ms=0
    )
    env = ScenarioEnv(scene)
    assert env.reset()[1]["frame"] == 33
    coast = np.zeros(2, np.float32)
    obs, reward, _, _, info = env.step(coast)
    assert info["frame"] == 66 and info["position_error_m"] is None and reward == 0
    assert obs["ego"][0] == pytest.approx(0.066)
    assert env.step(coast)[0]["ego"][0] == pytest.approx(0.100)
    assert env.render() is None
    env.close()


@pytest.mark.env
def test_scenario_env_requires_ego(recording):
    recording.set_ego(None)
    with pytest.raises(ValueError, match="ego vehicle"):
        ScenarioEnv(recording)
