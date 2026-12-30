# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for SMART map encoding and closed-loop replay."""

import pickle
import warnings
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import LineString

torch = pytest.importorskip("torch", reason="SMART tests require torch.")

from tactics2d.behavior import SmartBehaviorModel, SmartConfig
from tactics2d.behavior.smart.batch_builder import SmartBatchBuilder
from tactics2d.behavior.smart.map_decoder import SmartMapDecoder
from tactics2d.behavior.smart.map_tokenizer import MapTokenizer, reuse_map_geometry
from tactics2d.behavior.smart.prediction import SmartPrediction
from tactics2d.behavior.smart.primitives import segment_softmax
from tactics2d.behavior.smart.rollout import SmartRolloutRunner
from tactics2d.behavior.smart.tokens import LightType
from tactics2d.map.element import Lane, Map, Regulatory
from tactics2d.participant.element import Pedestrian, Vehicle
from tactics2d.participant.trajectory import State, Trajectory

# SMART assets are downloaded separately; ``asset_root`` points at them.
ASSET_ROOT = Path(__file__).resolve().parent.parent / "tactics2d/data/checkpoints/smart"


def test_segment_softmax_keeps_numerical_warnings_visible(monkeypatch):
    original = torch.Tensor.scatter_reduce_

    def reduce_with_warning(self, *args, **kwargs):
        warnings.warn("numeric diagnostic", RuntimeWarning)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "scatter_reduce_", reduce_with_warning)
    with pytest.warns(RuntimeWarning):
        weights = segment_softmax(torch.tensor([10.0, 11.0, -5.0]), torch.tensor([1, 1, 3]))
    assert weights[:2].sum().item() == pytest.approx(1)
    assert weights[2].item() == pytest.approx(1)


def test_smart_short_history_pads_before_the_first_observation():
    """Padding should precede even an irregularly observed history."""
    builder = SmartBatchBuilder(motion_tokenizer=object(), map_tokenizer=object())
    frames = builder.history_frames(1300, [1000, 1100, 1250, 1400])
    assert frames == [*range(200, 1000, 100), 1000, 1100, 1250]
    assert builder.history_frames(1300, [1400]) == list(range(300, 1400, 100))


def _lane(lane_id, y):
    points = [(x, y) for x in range(0, 37, 9)]
    return Lane(
        id_=lane_id,
        left_side=LineString([(x, y + 1.75) for x, _ in points]),
        right_side=LineString([(x, y - 1.75) for x, _ in points]),
        subtype="road",
        custom_tags={"centerline": np.asarray(points, dtype=float)},
    )


@pytest.fixture
def tokenizer(tmp_path):
    """Create a minimal local map codebook through the same interface as a released model."""
    path = tmp_path / "map_codebook.pkl"
    path.write_bytes(pickle.dumps({"sample_pt": np.zeros((1, 3, 2), dtype=np.float32)}))
    return MapTokenizer(SmartConfig(map_codebook=str(path), map_token_size=1, num_map_layers=1))


@pytest.fixture
def signal_map():
    map_ = Map(name="signal")
    map_.add_lane(_lane("A", 0.0))
    map_.add_regulatory(
        Regulatory(
            id_="light",
            subtype="traffic_light",
            position=(0.0, 0.0),
            custom_tags={
                "lane_id": "A",
                "states": [{"time_ms": 100, "state": "stop"}, {"time_ms": 300, "state": "go"}],
            },
        )
    )
    return map_


def test_smart_replay_tracks_signals_on_the_same_map(tokenizer, signal_map):
    with reuse_map_geometry():
        stop = tokenizer.build(signal_map, 100)
        unknown = tokenizer.build(signal_map, 200)
        go = tokenizer.build(signal_map, 300)

    assert stop.num_tokens > 0
    assert (stop.light_type == LightType.STOP).all()
    assert (unknown.light_type == LightType.UNKNOWN).all()
    assert (go.light_type == LightType.GO).all()
    torch.testing.assert_close(stop.pt_position, go.pt_position)


def test_smart_replay_releases_map_after_interruption(tokenizer, signal_map):
    def interrupted_replay():
        with reuse_map_geometry():
            tokenizer.build(signal_map, 100)
            raise RuntimeError("interrupt")

    with pytest.raises(RuntimeError, match="interrupt"):
        interrupted_replay()

    signal_map.add_lane(_lane("B", 6.0))
    updated = tokenizer.build(signal_map, 300)
    assert set(updated.pt_position[:, 1].tolist()) == {0.0, 6.0}


@pytest.mark.integration
def test_smart_refreshes_cached_map_encodings(tokenizer, signal_map):
    """A repeated inference must reflect current inputs, even if a caller edits a past output."""
    stop = tokenizer.build(signal_map, 100)
    go = tokenizer.build(signal_map, 300)
    codebook = {"traj_src": torch.zeros(1, 11, 2)}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        decoder = SmartMapDecoder(tokenizer.config, codebook).eval()
        replacement = SmartMapDecoder(tokenizer.config, codebook).eval()

    with torch.inference_mode():
        expected_stop = decoder(stop)["x_pt"]
        expected_go = decoder(go)["x_pt"]
        expected_updated = replacement(go)["x_pt"]
        assert not torch.allclose(expected_stop, expected_go)
        assert not torch.allclose(expected_go, expected_updated)

        with reuse_map_geometry():
            output = decoder(stop)["x_pt"]
            torch.testing.assert_close(output, expected_stop)
            output.zero_()
            torch.testing.assert_close(decoder(stop)["x_pt"], expected_stop)
            torch.testing.assert_close(decoder(go)["x_pt"], expected_go)
            decoder.load_state_dict(replacement.state_dict())
            torch.testing.assert_close(decoder(go)["x_pt"], expected_updated)


def _history_participants(count):
    """Record vehicles moving at 5 m/s on parallel paths."""
    participants = {}
    for agent_id in range(count):
        trajectory = Trajectory(id_=agent_id, fps=10)
        for frame in range(0, 4100, 100):
            trajectory.add_state(
                State(
                    frame=frame, x=5.0 * frame / 1000, y=8.0 * agent_id, heading=0.0, vx=5.0, vy=0.0
                )
            )
        participants[agent_id] = Vehicle(agent_id, "vehicle", trajectory=trajectory)
    return participants


class _LinearPredictor:
    """Predict twice the recorded speed, with an optional gap in the second interval."""

    def __init__(self, *, vehicle_only=True, missing=None):
        self.config = SmartConfig(vehicle_only=vehicle_only)
        self.missing = missing

    def predict_scene(self, participants, map_, frame, agent_ids=None, future_steps=None):
        agent_ids = list(agent_ids)
        if frame == 2100 and self.missing == "agent":
            agent_ids.remove(1)
        positions = np.zeros((len(agent_ids), future_steps, 2), dtype=float)
        headings = np.zeros((len(agent_ids), future_steps), dtype=float)
        available = np.ones(positions.shape[:2], dtype=bool)
        if frame == 2100 and self.missing == "step":
            available[agent_ids.index(1), -1] = False
        for row, agent_id in enumerate(agent_ids):
            state = participants[agent_id].trajectory.get_state(frame)
            positions[row, :, 0] = state.x + np.arange(1, future_steps + 1)
            positions[row, :, 1] = state.y
            headings[row] = state.heading
        return SmartPrediction(
            agent_ids=agent_ids,
            positions=positions,
            headings=headings,
            availabilities=available,
            frame_ms0=frame,
            step_ms=self.config.step_ms,
        )


@pytest.mark.integration
def test_smart_commits_the_final_partial_interval():
    participants = _history_participants(count=1)
    runner = SmartRolloutRunner(
        _LinearPredictor(), warmup_steps=11, planning_interval=10, scenario_steps=31
    )

    result = runner.run(participants, None, ego_id=0, start_frame=0, controlled_ids=[0])

    assert result.completed_steps == 18
    assert (result.committed_from_ms, result.committed_until_ms) == (1200, 2900)
    assert result.termination_reason == "completed"
    assert result.committed_ids == result.requested_ids == [0]
    trajectory = result.trajectories[0]
    assert trajectory.get_state(1200).x == pytest.approx(6.5)
    # The second planning cycle must start at the first cycle's predicted position.
    assert trajectory.get_state(2200).x == pytest.approx(16.5)
    assert trajectory.last_frame == result.frames[-1] == 2900
    assert trajectory.last_state.x == pytest.approx(23.5)
    assert participants[0].trajectory.get_state(2200).x == pytest.approx(11.0)


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.private_data
def test_smart_rollout_runs(womd_behavior_scene):
    """The released SMART integration completes a CPU rollout on WOMD data."""
    required = ["smart_waymo_ep0.pt", "motion_codebook.pkl", "map_codebook.pkl"]
    if not all((ASSET_ROOT / asset).exists() for asset in required):
        pytest.skip(f"Released SMART assets are not present under {ASSET_ROOT}.")
    model = SmartBehaviorModel.from_checkpoint(
        str(ASSET_ROOT / "smart_waymo_ep0.pt"),
        config=SmartConfig(asset_root=str(ASSET_ROOT)),
        device="cpu",
    )
    participants, map_, controlled_ids = womd_behavior_scene
    ego_id = controlled_ids[0]

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        result = model.rollout(
            participants,
            map_,
            ego_id=ego_id,
            start_frame=0,
            warmup_steps=11,
            planning_interval=10,
            scenario_steps=31,
            controlled_ids=controlled_ids,
        )

    assert result.ego_id == ego_id
    assert set(result.poses) == set(controlled_ids)
    assert result.completed_steps > 0
    assert ego_id in result.committed_ids
    assert result.controlled_ids == result.modeled_ids
    assert set(result.trajectories) == set(result.modeled_ids)


@pytest.mark.integration
@pytest.mark.parametrize("requested", ["absent", "pedestrian"])
def test_smart_checks_vehicle_eligibility_at_takeover(requested):
    participants = _history_participants(count=1 if requested == "absent" else 2)
    if requested == "pedestrian":
        participants[1] = Pedestrian(1, "pedestrian", trajectory=participants[1].trajectory)

    result = SmartRolloutRunner(_LinearPredictor(), scenario_steps=31).run(
        participants, None, ego_id=0, controlled_ids=iter([1, 0])
    )

    assert result.requested_ids == [1, 0]
    assert result.termination_reason == "controlled_prediction_unavailable"
    assert result.completed_steps == 0
    assert result.committed_from_ms is result.committed_until_ms is None
    assert not result.committed_ids
    assert not result.trajectories


@pytest.mark.integration
def test_smart_mixed_mode_keeps_the_requested_pedestrian_first():
    """Allow pedestrian-centered predictions when the model supports them."""
    model = _LinearPredictor(vehicle_only=False)
    participants = _history_participants(count=2)
    participants[1] = Pedestrian(1, "pedestrian", trajectory=participants[1].trajectory)

    result = SmartRolloutRunner(model, scenario_steps=31).run(
        participants, None, ego_id=0, controlled_ids=[1, 0]
    )

    assert result.termination_reason == "completed"
    assert result.requested_ids == result.committed_ids == [1, 0]


@pytest.mark.integration
@pytest.mark.parametrize("missing", ["agent", "step"])
def test_smart_rejects_incomplete_prediction_intervals(missing):
    """Test atomic rejection of missing agents and partially available predictions."""
    model = _LinearPredictor(missing=missing)
    participants = _history_participants(count=2)
    runner = SmartRolloutRunner(model, warmup_steps=11, planning_interval=10, scenario_steps=41)

    result = runner.run(participants, None, ego_id=0, start_frame=0, controlled_ids=[0, 1])

    assert result.frames[-1] == 2100
    assert result.termination_reason == "controlled_prediction_unavailable"
    assert result.completed_steps == 10
    assert result.committed_until_ms == 2100
    assert result.committed_ids == [0, 1]
    # Neither agent may advance beyond the last complete interval.
    for agent_id in result.committed_ids:
        trajectory = result.trajectories[agent_id]
        assert trajectory.last_frame == 2100
        assert trajectory.last_state.x == pytest.approx(15.5)
        assert participants[agent_id].trajectory.get_state(2200).x == pytest.approx(11.0)
