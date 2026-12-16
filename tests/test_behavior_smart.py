# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for the SMART behavior model (public API only)."""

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
from tactics2d.behavior.smart.rollout import SmartRolloutRunner
from tactics2d.behavior.smart.tokens import LightType
from tactics2d.map.element import Lane, Map, Regulatory
from tactics2d.participant.element import Pedestrian, Vehicle
from tactics2d.participant.trajectory import State, Trajectory

# SMART assets are downloaded separately; ``asset_root`` points at them.
ASSET_ROOT = Path(__file__).resolve().parent.parent / "tactics2d/data/checkpoints/smart"


def _state(frame, x, y, heading=0.0, speed=5.0):
    return State(
        frame=frame,
        x=x,
        y=y,
        heading=heading,
        vx=speed * np.cos(heading),
        vy=speed * np.sin(heading),
    )


def _vehicle(agent_id, frames, x=1.0, y=0.0, length=4.5, width=1.8):
    """Build a straight-moving vehicle over a frame grid."""

    trajectory = Trajectory(id_=agent_id, fps=10, stable_freq=False)
    for step, frame in enumerate(frames):
        trajectory.add_state(_state(frame, x + 0.5 * step, y))
    return Vehicle(agent_id, "vehicle", trajectory=trajectory, length=length, width=width)


def _lane(id_, centerline, subtype="road"):
    """Build a lane whose centerline is the given polyline."""

    points = np.asarray(centerline, dtype=float)
    left = LineString([(x, y + 1.75) for x, y in points])
    right = LineString([(x, y - 1.75) for x, y in points])
    return Lane(
        id_=id_,
        left_side=left,
        right_side=right,
        subtype=subtype,
        custom_tags={"centerline": points},
    )


def _straight_map():
    """Build a map with one long straight lane and nothing else."""

    map_ = Map(name="smart_test_map")
    map_.add_lane(_lane("A", [[0.0, 0.0], [9.0, 0.0], [18.0, 0.0], [27.0, 0.0], [36.0, 0.0]]))
    return map_


@pytest.mark.integration
def test_smart_replay_reuses_geometry_but_refreshes_signal(monkeypatch):
    """Test changing signals and disposal of geometry after an interrupted replay."""
    monkeypatch.setattr(
        "tactics2d.behavior.smart.map_tokenizer.load_codebook",
        lambda *args: {"sample_pt": np.zeros((1, 3, 2), dtype=np.float32)},
    )
    tokenizer = MapTokenizer(SmartConfig(map_token_size=1))
    map_ = _straight_map()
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
    with pytest.raises(RuntimeError, match="interrupt"):
        with reuse_map_geometry():
            stop = tokenizer.build(map_, 100)
            unknown = tokenizer.build(map_, 200)
            go = tokenizer.build(map_, 300)
            assert stop.num_tokens > 0
            assert stop.pt_token_idx is unknown.pt_token_idx is go.pt_token_idx
            assert (stop.light_type == LightType.STOP).all()
            assert (unknown.light_type == LightType.UNKNOWN).all()
            assert (go.light_type == LightType.GO).all()
            raise RuntimeError("interrupt")
    map_.add_lane(_lane("B", [[0.0, 6.0], [9.0, 6.0], [18.0, 6.0], [27.0, 6.0], [36.0, 6.0]]))
    assert tokenizer.build(map_, 300).num_tokens == 2 * go.num_tokens


@pytest.mark.integration
def test_smart_encoder_reuses_only_unchanged_inputs(monkeypatch):
    """Test exact reuse, signal and weight invalidation, and rollout isolation."""
    monkeypatch.setattr(
        "tactics2d.behavior.smart.map_tokenizer.load_codebook",
        lambda *args: {"sample_pt": np.zeros((1, 3, 2), dtype=np.float32)},
    )
    config = SmartConfig(map_token_size=1, num_map_layers=1)
    tokens = MapTokenizer(config).build(_straight_map(), 100)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        decoder = SmartMapDecoder(config, {"traj_src": torch.zeros(1, 11, 2)}).eval()
    calls = []
    decoder.pt2pt_layers[0].register_forward_hook(lambda *args: calls.append(1))
    with torch.inference_mode():
        with reuse_map_geometry():
            first = decoder(tokens)["x_pt"]
            assert torch.equal(first, decoder(tokens)["x_pt"])
            assert len(calls) == 1
            tokens.light_type.fill_(LightType.STOP)
            changed = decoder(tokens)["x_pt"]
            assert len(calls) == 2
            decoder.light_pl_emb.weight[LightType.STOP, 0].add_(1.0)
            updated = decoder(tokens)["x_pt"]
            assert len(calls) == 3
        assert torch.equal(updated, decoder(tokens)["x_pt"])
        assert not torch.equal(first, changed)
        assert not torch.equal(changed, updated)
        assert len(calls) == 4


def _history_participants(count=3, spacing=8.0, frames=None):
    """Build a column of vehicles with a full history ending at 1000 ms."""

    if frames is None:
        frames = range(0, 1100, 100)
    return {index: _vehicle(index, frames, x=0.0, y=spacing * index) for index in range(count)}


class _ShortHorizonSmartModel:
    def __init__(self, config):
        self.config = config
        self.requested_steps = []

    def predict_scene(self, participants, map_, frame, agent_ids=None, future_steps=None):
        del map_
        self.requested_steps.append(future_steps)
        agent_ids = list(agent_ids)
        positions = np.zeros((len(agent_ids), future_steps, 2), dtype=float)
        headings = np.zeros((len(agent_ids), future_steps), dtype=float)
        for row, agent_id in enumerate(agent_ids):
            state = participants[agent_id].trajectory.get_state(frame)
            positions[row, :, 0] = state.x + np.arange(1, future_steps + 1) * 0.5
            positions[row, :, 1] = state.y
            headings[row] = state.heading
        return SmartPrediction(
            agent_ids=agent_ids,
            positions=positions,
            headings=headings,
            availabilities=np.ones(positions.shape[:2], dtype=bool),
            frame_ms0=frame,
            step_ms=self.config.step_ms,
        )


@pytest.mark.integration
def test_smart_closed_loop_requests_only_committed_future():
    """Test the shorter last interval and the window of executed predictions."""
    config = SmartConfig()
    model = _ShortHorizonSmartModel(config)
    participants = _history_participants(count=1, frames=range(0, 4100, 100))
    runner = SmartRolloutRunner(
        model, config=config, warmup_steps=11, planning_interval=10, scenario_steps=31
    )

    result = runner.run(participants, _straight_map(), ego_id=0, start_frame=0, controlled_ids=[0])

    assert model.requested_steps == [10, 8]
    assert result.completed_steps == 18
    assert (result.committed_from_ms, result.committed_until_ms) == (1200, 2900)
    assert result.termination_reason == "completed"
    assert result.committed_ids == result.requested_ids == [0]


@pytest.mark.integration
@pytest.mark.slow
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
    assert result.frames
    assert result.cycles > 0
    assert result.controlled_ids == result.modeled_ids
    assert set(result.trajectories) == set(result.modeled_ids)


@pytest.mark.integration
def test_smart_unavailable_request_before_first_commit():
    """Test that an absent requested agent stops the interval before decoding."""
    model = _ShortHorizonSmartModel(SmartConfig())
    participants = _history_participants(count=1, frames=range(0, 4100, 100))
    result = SmartRolloutRunner(model, scenario_steps=31).run(
        participants, _straight_map(), ego_id=0, controlled_ids=iter([1, 0])
    )
    assert not model.requested_steps
    assert result.requested_ids == [1, 0]
    assert result.termination_reason == "controlled_prediction_unavailable"
    assert result.completed_steps == 0
    assert result.committed_from_ms is result.committed_until_ms is None
    assert not result.committed_ids
    assert not result.trajectories


@pytest.mark.integration
def test_smart_vehicle_only_rejects_a_requested_pedestrian_before_decoding():
    """A visible pedestrian cannot center a vehicle-only prediction."""
    config = SmartConfig(vehicle_only=True)
    builder = SmartBatchBuilder(config, motion_tokenizer=object(), map_tokenizer=object())
    model = SmartBehaviorModel(config=config, policy=object(), builder=builder)
    participants = _history_participants(count=2, frames=range(0, 3100, 100))
    participants[1] = Pedestrian(1, "pedestrian", trajectory=participants[1].trajectory)

    result = model.rollout(participants, _straight_map(), ego_id=0, controlled_ids=[1, 0])

    assert result.termination_reason == "controlled_prediction_unavailable"
    assert result.requested_ids == [1, 0]
    assert result.cycles == result.completed_steps == 0
    assert not result.committed_ids


@pytest.mark.integration
def test_smart_mixed_mode_keeps_the_requested_pedestrian_first():
    """Allow pedestrian-centered predictions when the model supports them."""
    model = _ShortHorizonSmartModel(SmartConfig(vehicle_only=False))
    participants = _history_participants(count=2, frames=range(0, 3100, 100))
    participants[1] = Pedestrian(1, "pedestrian", trajectory=participants[1].trajectory)

    result = SmartRolloutRunner(model, scenario_steps=31).run(
        participants, _straight_map(), ego_id=0, controlled_ids=[1, 0]
    )

    assert result.termination_reason == "completed"
    assert result.requested_ids == result.committed_ids == [1, 0]


class _MissingControlledSmartModel(_ShortHorizonSmartModel):
    def __init__(self, config, missing_availability=False):
        super().__init__(config)
        self.calls = 0
        self.missing_availability = missing_availability

    def predict_scene(self, participants, map_, frame, agent_ids=None, future_steps=None):
        self.calls += 1
        selected = list(agent_ids)
        if self.calls == 2 and not self.missing_availability:
            selected.remove(1)
        prediction = super().predict_scene(participants, map_, frame, selected, future_steps)
        if self.calls == 2 and self.missing_availability:
            prediction.availabilities[prediction.agent_ids.index(1), 0] = False
        return prediction


@pytest.mark.integration
@pytest.mark.parametrize("missing_availability", [False, True])
def test_smart_closed_loop_stops_when_controlled_prediction_is_missing(missing_availability):
    """Test atomic rejection of missing agents and partially available predictions."""
    config = SmartConfig()
    model = _MissingControlledSmartModel(config, missing_availability)
    participants = _history_participants(count=2, frames=range(0, 5100, 100))
    runner = SmartRolloutRunner(
        model, config=config, warmup_steps=11, planning_interval=10, scenario_steps=41
    )

    result = runner.run(
        participants, _straight_map(), ego_id=0, start_frame=0, controlled_ids=[0, 1]
    )

    assert result.frames[-1] == 2100
    assert result.termination_reason == "controlled_prediction_unavailable"
    assert result.completed_steps == 10
    assert result.committed_until_ms == 2100
    assert result.committed_ids == [0, 1]
    assert result.trajectories[0].last_frame == 2100
    assert result.trajectories[1].last_frame == 2100
    assert not result.trajectories[1].has_state(2200)
