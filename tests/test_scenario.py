# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Offline regression tests for typed IDs, isolated sampling, maps and standalone IO."""

import csv
import gzip
import json
import math
import shlex
import sys
from fractions import Fraction
from pathlib import Path
from runpy import run_path

import numpy as np
import pytest
from shapely.geometry import LinearRing, LineString, box

from hooks import scenario_tutorial
from tactics2d.map.element import Area, Junction, Lane, Map, Node, Regulatory, RoadLine
from tactics2d.map.extraction import MapFilter
from tactics2d.map.parser import XODRParser
from tactics2d.participant.element import Cyclist, Obstacle, Other, Pedestrian, Vehicle
from tactics2d.participant.trajectory import State, Trajectory
from tactics2d.routing import Router
from tactics2d.scenario import (
    ParticipantFilter,
    Region,
    Scenario,
    ScenarioBuilder,
    validate_manifests,
)

pytestmark = pytest.mark.dataset_parser


def actor(key="AV", frames=(0,), fps=10, kind=Vehicle, x=0):
    trajectory = Trajectory(key, fps, stable_freq=False)
    for t in frames:
        trajectory.add_state(State(t, x + t / 1000, 0, vx=1, vy=0, heading=0))
    return kind(key, trajectory=trajectory, length=4, width=2)


def _single_frame(participants, map_=None, **options):
    return ScenarioBuilder(participants, map_).build(
        start_time_ms=0, duration_s=0.1, fps=10, **options
    )


@pytest.fixture
def eight_second_recording():
    return {"AV": actor(frames=range(0, 8000, 100))}


@pytest.fixture(params=["tactics", "pt"])
def scene_format(request):
    if request.param == "pt":
        pytest.importorskip("torch")
    return request.param


def road():
    m = Map("test")
    for i in range(3):

        def line(y):
            return LineString([(i * 10, y), (i * 10 + 10, y)])

        lane = Lane(
            i,
            line(2),
            line(-2),
            centerline=line(0),
            speed_limit=36,
            line_ids={"left": [f"L{i}"], "right": []},
            regulatory_ids={"signal"} if i == 1 else set(),
        )
        if i:
            lane.predecessors.add(i - 1)
            m.lanes[i - 1].successors.add(i)
        m.add_roadline(RoadLine(f"L{i}", line(2)))
        m.add_lane(lane)
    m.add_area(Area("cross", box(14, -2, 16, 2)))
    m.add_node(Node("point", 15, 0))
    m.add_regulatory(
        Regulatory(
            "signal",
            subtype="traffic_light",
            dynamic=True,
            ways={1: "refers"},
            custom_tags={"lane_id": 1, "states": [{"time_ms": t} for t in [0, 3900, 4000, 7999]]},
        )
    )
    m.add_junction(Junction("junction", lane_links=[(0, 1), (1, 2)]))
    return m


@pytest.mark.smoke
def test_disjoint_grid_and_no_aliasing():
    p = actor(frames=range(0, 8000, 40), fps=25)
    builder = ScenarioBuilder({"AV": p})
    a, b = builder.windows(duration_s=4, fps=10, ego_id="AV")
    assert a.time_range == (0, 4000) and b.time_range == (4000, 8000)
    assert a.frames == list(range(0, 4000, 100)) == a.ego.trajectory.frames
    assert b.frames == list(range(4000, 8000, 100)) == b.ego.trajectory.frames
    assert set(a.frames).isdisjoint(b.frames)
    assert a.interpolated_frames["AV"] == list(range(100, 4000, 200))
    assert a.ego.get_state(100).x == pytest.approx(0.1)
    a.ego.get_state(0).x = 9
    assert p.get_state(0).x == 0
    assert p.trajectory.last_frame == 7960


@pytest.mark.parametrize(
    "stride, error", [(0, "positive"), (-1, "positive"), (2, "Overlapping"), (3.999, "Overlapping")]
)
def test_reject_invalid_stride_before_export(tmp_path, stride, error):
    builder = ScenarioBuilder({"AV": actor(frames=(0, 4000, 7900))})
    with pytest.raises(ValueError, match=error):
        builder.export(tmp_path, duration_s=4, fps=10, stride_s=stride)
    assert not list(tmp_path.iterdir())


def test_guard_interpolation_at_both_boundaries():
    p = actor(frames=[0, 80, 180, 220, 320, 380], fps=5)
    a, b = ScenarioBuilder({"AV": p}).windows(duration_s=0.2, fps=20, ego_id="AV")
    assert 200 not in b.ego.trajectory.frames
    assert 150 in a.ego.trajectory.frames
    p = actor(frames=[0, 100, 200, 300, 400])
    a, b = ScenarioBuilder({"AV": p}).windows(duration_s=0.2, fps=20, ego_id="AV")
    assert 150 not in a.ego.trajectory.frames
    assert b.ego.trajectory.first_frame == 200


def test_skip_tail_and_gapped_stride():
    b = ScenarioBuilder({"AV": actor(frames=range(50, 1000, 100))})
    windows = b.windows(duration_s=0.3, stride_s=0.4, fps=10)
    assert [s.time_range for s in windows] == [(50, 350), (450, 750)]


def test_fractional_period_and_shortest_rotation():
    frames = [i * 1000 // 30 for i in range(60)]
    p = actor(frames=frames, fps=30)
    a, b = ScenarioBuilder({"AV": p}).windows(duration_s=1, fps=30)
    assert a.frames + b.frames == frames
    p = actor(frames=[0, 100, 300])
    p.get_state(0).heading = math.radians(179)
    p.get_state(100).heading = math.radians(-179)
    s = ScenarioBuilder({"AV": p}).build(start_time_ms=0, duration_s=0.3, fps=20, ego_id="AV")
    assert s.ego.get_state(50).heading == pytest.approx(math.pi)
    assert s.ego.trajectory.frames == [0, 50, 100]


def test_standalone_roundtrip_and_ids(tmp_path, scene_format):
    keys = ["AV", "001", 1, "1", 0]
    participants = {
        k: actor(k, frames=range(0, 4000, 40), fps=25, kind=c)
        for k, c in zip(keys, [Vehicle, Other, Pedestrian, Cyclist, Obstacle])
    }
    m = road()
    scene = ScenarioBuilder(
        participants, m, metadata={"source": "AV2", "ids": {1: "one", "1": "text"}}
    ).build(
        start_time_ms=0,
        duration_s=4,
        fps=10,
        ego_id="AV",
        target_ids=["001", 1],
        groups={"pair": ["1", 0]},
    )
    scene.add_group("all", keys)
    scene.ego.tracks_to_predict = True
    observation = scene.ego.get_state(0)
    observation.length, observation.width, observation.height = 4.5, 1.8, 1.6
    observation.confidence = None
    path = tmp_path / f"one.{scene_format}"
    scene.save(path)
    assert list(tmp_path.iterdir()) == [path]
    result = Scenario.load(path)
    assert list(result.participants) == keys
    assert result.ego.id_ == "AV" and result.ego.tracks_to_predict
    observed = result.ego.get_state(0)
    assert (observed.length, observed.width, observed.height) == (4.5, 1.8, 1.6)
    assert observed.confidence is None
    assert not hasattr(result.ego.get_state(100), "confidence")
    assert [p.id_ for p in result.targets] == ["001", 1]
    result.set_ego(0)
    assert result.ego.id_ == 0
    assert result.groups == scene.groups and result.metadata == scene.metadata
    assert result.map_.lanes[1].speed_limit == 10
    assert result.map_.lanes[1].successors == {2}
    assert result.map_.junctions["junction"].lane_links == [(0, 1), (1, 2)]
    assert result.map_.query_point((15, 0))
    assert result.map_.regulations["signal"].custom_tags["states"] == [
        {"time_ms": 0},
        {"time_ms": 3900},
    ]
    assert len(m.regulations["signal"].custom_tags["states"]) == 4
    for key in keys:
        assert type(result.participants[key]) is type(participants[key])
        assert result.participants[key].trajectory.frames == scene.frames


def test_map_only_scenario_roundtrip(tmp_path):
    source = Map("plaza")
    source.add_area(Area("square", box(-2, -2, 2, 2), subtype="walkway"))
    scene = Scenario("plaza", {}, source, (0, 50), fps=20)
    path = tmp_path / "plaza.tactics"
    assert scene.save(path) == []
    restored = Scenario.load(path)
    assert restored.frames == [0]
    assert restored.participants == {}
    assert restored.ego is None
    assert restored.map_.areas["square"].geometry.equals(source.areas["square"].geometry)


@pytest.mark.parametrize(
    "participants, source, error",
    [
        ({}, None, "Empty scenario"),
        ({}, Map, "Empty scenario"),
        (None, road, "participant dictionary"),
        ([], road, "participant dictionary"),
    ],
    ids=["no-map", "empty-map", "missing-participants", "participant-list"],
)
def test_invalid_map_only_scenario(participants, source, error):
    map_ = source() if source else None
    with pytest.raises(ValueError, match=error):
        Scenario("invalid", participants, map_, (0, 8000), fps=10).validate()


def test_map_only_scenario_validates_annotations_and_map():
    scene = Scenario("invalid", {}, road(), (0, 50), fps=20, ego_id="AV")
    with pytest.raises(ValueError, match="Unknown participant"):
        scene.validate()
    scene.set_ego(None)
    with pytest.raises(ValueError, match="Out-of-window state"):
        scene.validate()


def test_builder_rejects_empty_selection_even_with_map():
    with pytest.raises(ValueError, match="No participants"):
        _single_frame(
            {"AV": actor()}, road(), participant_filter=ParticipantFilter(exclude_ids=["AV"])
        )


@pytest.mark.parametrize(
    "fps, duration_ms, starts, invalid_period",
    [(10, 4000, [0, 4000], 40), (30, 1000, [0], 1000 / 30 + 0.1)],
    ids=["integer-period", "fractional-period"],
)
def test_export_config_frame_grid(tmp_path, fps, duration_ms, starts, invalid_period):
    count = fps * duration_ms // 1000
    frames = [i * 1000 // fps for i in range(count * len(starts))]
    builder = ScenarioBuilder({"AV": actor(frames=frames, fps=fps)}, recording_id="test")
    settings = dict(
        target_FPS=fps, target_frame_length=1000 / fps, scenario_time_length=duration_ms
    )
    config = {"data_processing": settings}
    path = builder.export_config(tmp_path, config, workers=2, ego_id="AV")
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    assert [row["start_ms"] for row in rows] == [str(t) for t in starts]
    for row, start in zip(rows, starts, strict=True):
        assert row["file"] == f"scene_{start}.tactics"
        assert row["stop_ms_exclusive"] == str(start + duration_ms)
        assert json.loads(row["ego"]) == "AV"
        scene = Scenario.load(tmp_path / row["file"])
        assert scene.num_frames == count
        assert scene.frames == [start + t for t in frames[:count]]
    with pytest.raises(FileExistsError):
        builder.export_config(tmp_path, config)
    settings["target_frame_length"] = invalid_period
    with pytest.raises(ValueError, match="target_frame_length.*disagrees"):
        builder.export_config(tmp_path, config)


def test_window_local_filters_and_protected_annotations():
    positions = {"AV": 100, 1: 0, "1": 10, "group": 80, "far": 150}
    participants = {k: actor(k, frames=range(0, 4000, 100), x=x) for k, x in positions.items()}
    b = ScenarioBuilder(participants)
    s = b.build(
        start_time_ms=0,
        duration_s=4,
        fps=10,
        ego_id="AV",
        target_selector=lambda p: ["1"],
        groups={"other": ["group"]},
        region=Region.circle((0, 0), 1),
        participant_filter=ParticipantFilter(max_count=4),
    )
    assert set(s.participants) == {"AV", 1, "1", "group"}
    assert s.participants[1].trajectory.frames == list(range(0, 4000, 100))
    with pytest.raises(ValueError, match="exclude"):
        b.build(
            start_time_ms=0,
            duration_s=4,
            fps=10,
            ego_id="AV",
            participant_filter=ParticipantFilter(exclude_ids=["AV"]),
        )
    with pytest.raises(ValueError, match="Unknown"):
        s.set_ego("unknown")
    with pytest.raises(ValueError, match="collection"):
        s.set_targets("AV")
    with pytest.raises(ValueError, match="Duplicate"):
        s.set_targets([1, 1])
    s.set_ego(1)
    assert s.ego.id_ == 1


@pytest.mark.map_element
def test_map_extraction_topology_and_boundary(tmp_path):
    original = road()
    s = _single_frame(
        {"AV": actor(x=13)},
        original,
        region=Region.bbox(12, 18, -3, 3),
        map_filter=MapFilter(mode="clip"),
    )
    lane = s.map_.lanes[1]
    assert lane.left_side.bounds == (12, 2, 18, 2)
    assert list(lane.explicit_centerline.coords) == [(12, 0), (18, 0)]
    assert s.map_.roadlines["L1"].geometry.equals(lane.left_side)
    assert lane.successors == lane.predecessors == set()
    assert s.external_links == {1: {"predecessors": {0}, "successors": {2}}}
    assert original.lanes[1].successors == {2}
    assert original.lanes[1].left_side.length == 10
    assert set(s.map_.regulations) == {"signal"} and set(s.map_.nodes) == {"point"}
    s.save(tmp_path / "map.tactics")
    assert Scenario.load(tmp_path / "map.tactics").external_links == s.external_links
    expanded, removed = MapFilter(topology_depth=1).extract(original, Region.bbox(12, 18, -3, 3))
    assert set(expanded.lanes) == {0, 1, 2} and not removed


def test_invalid_window_and_geometry():
    with pytest.raises(ValueError, match="clip"):
        MapFilter(mode="clip").extract(road(), box(12, -1, 18, 1))
    builder = ScenarioBuilder({"AV": actor(frames=(0, 100))})
    with pytest.raises(ValueError, match="duration"):
        builder.build(start_time_ms=0, duration_s=0.123, fps=10)
    with pytest.raises(ValueError, match="ID"):
        ScenarioBuilder({True: actor(True)})


def test_scenario_io_validation(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    s = _single_frame({"AV": actor()})
    with pytest.raises(ImportError, match="PyTorch"):
        s.save(tmp_path / "a.pt")
    assert not list(tmp_path.iterdir())
    s.save(tmp_path / "a.tactics")
    with gzip.open(tmp_path / "a.tactics", "wt") as f:
        json.dump({"schema": "unknown"}, f)
    with pytest.raises(ValueError, match="schema"):
        Scenario.load(tmp_path / "a.tactics")
    s.participants["AV"].get_state(0).x = np.nan
    with pytest.raises(ValueError, match="Invalid state"):
        s.validate()


def test_manifest_audit_across_batches(tmp_path, eight_second_recording):
    original = ScenarioBuilder(eight_second_recording, recording_id="site:01")
    a = original.export(tmp_path / "a", duration_s=4, fps=10)
    b = original.export(tmp_path / "b", duration_s=4, start_time_ms=3900, fps=10)
    other = ScenarioBuilder(eight_second_recording, recording_id="site:02")
    c = other.export(tmp_path / "c", duration_s=8, fps=10)
    assert validate_manifests(c, a) == 3
    with pytest.raises(ValueError, match="Overlapping windows"):
        validate_manifests(b, c, a)
    bad = tmp_path / "bad.csv"
    bad.write_text("recording_id,start_ms,stop_ms_exclusive\na,2,1\n")
    with pytest.raises(ValueError, match="Invalid recording"):
        validate_manifests(bad)


def test_map_diagnostics_and_signal_isolation(tmp_path, eight_second_recording):
    source = road()
    lane = source.lanes[1]
    lane.successors.add("missing")
    lane.right_side = lane.right_side.reverse()

    lane.geometry = LinearRing([*lane.left_side.coords, *reversed(lane.right_side.coords)])
    b = ScenarioBuilder(eight_second_recording, source)
    manifest = b.export(tmp_path, duration_s=4, fps=10)
    with manifest.open() as stream:
        rows = list(csv.DictReader(stream))
    diagnostics = json.loads(rows[0]["warnings"])
    assert diagnostics and diagnostics == Scenario.load(tmp_path / rows[0]["file"]).validate()
    scene = Scenario.load(tmp_path / rows[1]["file"])
    assert scene.external_links[1]["successors"] == {"missing"}
    assert not scene.map_.lanes[1].geometry.is_valid
    states = scene.map_.regulations["signal"].custom_tags["states"]
    # The signal at 7999 ms lies inside the requested window [4000, 8000),
    # but the final observation in this 10 Hz recording is at 7900 ms.
    assert [s["time_ms"] for s in states] == [4000]
    states.append({"time_ms": 3999})
    with pytest.raises(ValueError, match="Out-of-window"):
        scene.validate()
    with pytest.raises(ValueError, match="invalid outline"):
        MapFilter(mode="clip").extract(source, box(11, -3, 19, 3))


def test_cropped_endpoints_and_junctions(tmp_path):
    source = road()
    for i, lane in source.lanes.items():
        lane.custom_tags = {"xodr_road_id": str(i), "xodr_lane_id": -1}
    child = Junction(
        "c", incoming_road="0", connecting_road="1", lane_links=[("-1", "-1"), ("-1", "-2")]
    )
    source.add_junction(Junction("xodr", connections={"c": child}))
    region = box(2, -3, 18, 3)
    selected = _single_frame(
        {"AV": actor(x=5)}, source, region=region, map_filter=MapFilter(mode="clip")
    )
    selected.save(tmp_path / "clip.tactics")
    result = Scenario.load(tmp_path / "clip.tactics")
    assert result.map_.junctions["xodr"].connections["c"].lane_links == [("-1", "-1")]
    assert result.map_.junctions["junction"].lane_links == [(0, 1)]
    assert result.map_.lanes[0].successors == {1}
    separated, removed = MapFilter(mode="clip").extract(
        source, box(2, -3, 8, 3).union(box(12, -3, 18, 3))
    )
    assert not separated.junctions
    assert not separated.lanes[0].successors and not separated.lanes[1].predecessors
    assert removed[0]["successors"] == {1}
    assert child.lane_links == [("-1", "-1"), ("-1", "-2")]


def test_recording_limit_and_unknown_rate():
    p = actor(frames=[0, 80, 120], fps=None)
    b = ScenarioBuilder({"AV": p}, time_range=(0, 100))
    s = b.build(start_time_ms=0, duration_s=0.2, fps=10, max_gap_ms=100)
    assert s.participants["AV"].trajectory.frames == [0]
    s = ScenarioBuilder({"AV": p}).build(start_time_ms=0, duration_s=0.2, fps=10)
    assert s.participants["AV"].trajectory.frames == [0]


def test_partial_batch_not_published(tmp_path):
    b = ScenarioBuilder({"AV": actor()}, time_range=(0, 100))
    with pytest.raises(ValueError, match="No participants"):
        b.export(tmp_path, duration_s=0.1, fps=10, workers=2)
    assert not (tmp_path / "manifest.csv").exists()


def test_render_groups():
    plt = pytest.importorskip("matplotlib.pyplot")
    scene = _single_frame({"AV": actor()}, road(), ego_id="AV", groups={"pair": ["AV"]})
    ax = scene.visualize(labels=True)
    assert ax.texts[0].get_text() == "'AV' pair"
    plt.close(ax.figure)


@pytest.mark.parametrize("history,future,count", [(10, 30, 2), (30, 50, 1)])
def test_research_profile(tmp_path, eight_second_recording, history, future, count):
    profile = {
        "sample_rate_hz": 10,
        "history_steps": history,
        "future_steps": future,
        "data_root": "unused",
    }
    manifest = ScenarioBuilder(eight_second_recording).export_config(tmp_path, profile)
    assert validate_manifests(manifest) == count
    scene = Scenario.load(tmp_path / "scene_0.tactics")
    assert scene.num_frames == history + future
    assert "history_steps" not in scene.metadata


def test_xodr_route_after_local_export(tmp_path):
    path = Path(__file__).parent / "cases/XodrSamples/FourWayStop.xodr"
    m = XODRParser().parse(str(path))
    lanes = {
        (lane.custom_tags["xodr_road_id"], lane.custom_tags["xodr_lane_id"]): lane
        for lane in m.lanes.values()
    }
    route = [lanes[road_id, -1] for road_id in ("0", "24", "1")]
    start, goal = (
        lane.centerline().interpolate(0.5, normalized=True) for lane in (route[0], route[2])
    )
    region = LineString([start, goal]).buffer(5)
    scene = _single_frame({"AV": actor()}, m, ego_id="AV", region=region)
    scene.save(tmp_path / "junction.tactics")
    restored = Scenario.load(tmp_path / "junction.tactics")
    assert restored.map_.junctions and len(restored.map_.lanes) < len(m.lanes)
    router = Router(participant="car", include_neighbors=False, close_gaps=False)
    planned = router.plan(restored.map_, (start.x, start.y), (goal.x, goal.y))
    assert planned.lane_ids == [lane.id_ for lane in route]


def test_direct_selection_keeps_required_participants():
    participants = {0: actor(0), 1: actor(1, kind=Pedestrian), 2: actor(2, kind=Pedestrian)}
    policy = ParticipantFilter(types=("vehicle",))
    selected = policy.select(participants, region=None, required={1}, fps=10)
    assert list(selected) == [0, 1]
    assert selected is not participants
    assert all(selected[key] is participants[key] for key in selected)


def test_direct_selection_validates_time_and_ids_even_when_selection_is_forced():
    participants = {1: actor(1)}
    policy = ParticipantFilter()
    for rate in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="fps"):
            policy.select(participants, region=None, required={1}, fps=rate)
    with pytest.raises(ValueError, match="ID"):
        policy.select(participants, region=None, required={True}, fps=10)


def test_filter_ids_are_typed():
    b = ScenarioBuilder({1: actor(1), "1": actor("1")})
    options = dict(duration_s=0.1, fps=10, start_time_ms=0)
    s = b.build(**options, participant_filter=ParticipantFilter(exclude_ids=("1",)))
    assert list(s.participants) == [1]
    with pytest.raises(ValueError, match="Required participants"):
        b.build(**options, ego_id="AV", region=lambda participants: participants["AV"])


@pytest.mark.parametrize("roi", [None, box(0, -3, 22, 3)])
def test_signal_states_obey_inclusive_recording_end(roi):
    source = road()
    source.regulations["signal"].custom_tags["states"].append({"time_ms": 3950})
    b = ScenarioBuilder({"AV": actor(frames=(0, 3900, 4000))}, source, time_range=(0, 3900))
    scene = next(b.windows(duration_s=4, fps=10, region=roi))
    assert scene.time_range == (0, 4000)
    assert [s["time_ms"] for s in scene.map_.regulations["signal"].custom_tags["states"]] == [
        0,
        3900,
    ]


def test_derived_speed_is_independent_of_prior_reads():
    p = actor(frames=[0, 100])
    p.get_state(100).vx = -1
    b = ScenarioBuilder({"AV": p})

    def midpoint():
        return b.build(start_time_ms=0, duration_s=0.15, fps=20, ego_id="AV").ego.get_state(50)

    before = midpoint()
    assert p.get_state(0).speed == p.get_state(100).speed == 1
    after = midpoint()
    assert before.speed == after.speed == 0
    p.get_state(0).set_speed(3)
    p.get_state(100).set_speed(5)
    assert midpoint().speed == 4


def test_metadata_array_roundtrip(tmp_path, scene_format):
    scene = _single_frame({"AV": actor()})
    path = tmp_path / f"sample.{scene_format}"
    arrays = [np.zeros(shape, dtype=np.float32) for shape in [(0, 3), (2, 0, 3), (), (2, 3)]]
    scene.metadata["arrays"] = arrays
    scene.save(path)
    saved = path.read_bytes()
    restored = Scenario.load(path).metadata["arrays"]
    for original, loaded in zip(arrays, restored, strict=True):
        assert original.dtype == loaded.dtype
        np.testing.assert_array_equal(original, loaded)

    invalid = [np.array([1, 2], dtype=object), float("inf"), np.array([np.nan])]
    if np.dtype(np.longdouble).itemsize > 8:
        invalid += [np.longdouble(1), np.array([1], dtype=np.longdouble)]
    for value in invalid:
        scene.metadata["data"] = value
        with pytest.raises(ValueError, match="metadata.*data.*(finite|dtype)"):
            scene.save(path)
        assert path.read_bytes() == saved


@pytest.mark.parametrize(
    "options, error", [({"custom_filter": 42}, "callable"), ({"exclude_ids": (True,)}, "ID")]
)
def test_invalid_participant_filter(options, error):
    with pytest.raises(ValueError, match=error):
        ParticipantFilter(**options)


@pytest.fixture(scope="module")
def av2_recording(tmp_path_factory):
    import pandas as pd

    source = tmp_path_factory.mktemp("av2")
    track, map_file = source / "tracks.parquet", source / "map.json"
    # The pedestrian needs the extra 5 m buffer around the 15 m ego region.
    tracks = [("AV", "vehicle", 0), ("001", "pedestrian", 18), ("far", "vehicle", 40)]
    rows = [
        dict(
            track_id=key,
            object_type=kind,
            timestep=i,
            position_x=i / 10,
            position_y=y,
            heading=0.0,
            velocity_x=1.0,
            velocity_y=0.0,
        )
        for key, kind, y in tracks
        for i in range(80)
    ]
    pd.DataFrame(rows).to_parquet(track, engine="fastparquet", index=False)
    areas = {}
    for key, y in enumerate((0, 40), start=1):
        bounds = [(-2, y - 2), (10, y - 2), (10, y + 20), (-2, y + 20)]
        areas[str(key)] = dict(id=key, area_boundary=[dict(x=x, y=y0) for x, y0 in bounds])
    map_file.write_text(json.dumps({"drivable_areas": areas}), encoding="utf-8")
    return track, map_file


@pytest.mark.integration
def test_scenario_tutorial_commands(av2_recording, tmp_path, monkeypatch, capsys):
    source = str(av2_recording[0].parent)
    tutorial = scenario_tutorial.TUTORIAL
    monkeypatch.chdir(tmp_path)
    # Match script imports without invoking pytest's legacy pkg_resources hook.
    monkeypatch.setattr(sys, "path", [str(tutorial), *sys.path])
    for line in scenario_tutorial.commands().splitlines():
        interpreter, script, *args = shlex.split(line)
        assert interpreter == "python"
        path = (tutorial.parents[1] / script).resolve()
        assert path in (scenario_tutorial.EXPORT_SCRIPT, scenario_tutorial.REPLAY_SCRIPT)
        args = [source if arg == "$AV2_SCENE" else arg for arg in args]
        monkeypatch.setattr(sys, "argv", [str(path), *args])
        run_path(str(path), run_name="__main__")

    output = capsys.readouterr().out.splitlines()
    assert output[0].startswith("Exported 2 windows")
    assert output[-1].startswith("3900 ")
    scene = Scenario.load(tmp_path / "samples/scene_0.tactics")
    assert scene.time_range == (0, 4000)
    assert scene.metadata["recording_id"] == "av2/tracks"
    assert scene.ego_id == "AV" and set(scene.participants) == {"AV", "001"}
    assert set(scene.map_.areas) == {"1"}


@pytest.mark.integration
def test_scenario_quickstart_annotation_and_replay(av2_recording, tmp_path, monkeypatch, capsys):
    # Execute the same standalone code block a reader copies from either language.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AV2_SCENE", str(av2_recording[0].parent))
    script = tmp_path / "quickstart.py"
    script.write_text(scenario_tutorial.examples()["build-a-window"], encoding="utf-8")
    run_path(str(script), run_name="__main__")
    output = capsys.readouterr().out.splitlines()
    assert [int(line.split()[0]) for line in output] == list(range(0, 4000, 100))

    examples = run_path(str(scenario_tutorial.REPLAY_SCRIPT))
    scene = Scenario.load(tmp_path / "window.tactics")
    assert scene.map_ is None
    assert set(examples["select_vehicles"](scene)) == {"AV", "far"}

    path = tmp_path / "annotated.tactics"
    examples["annotate"](scene, path)
    assert Scenario.load(tmp_path / "window.tactics").ego_id is None
    restored = Scenario.load(path)
    assert restored.ego_id == "AV" and restored.target_ids == ["AV"]
    assert restored.groups == {"focus": ["AV"]}
    frames, observations = zip(*examples["replay"](restored))
    assert frames == tuple(scene.frames)
    assert observations[-1]["AV"].x == pytest.approx(3.9)
    assert [frame for frame, _ in examples["replay"](_single_frame({"AV": actor()}))] == [0]


@pytest.mark.integration
def test_scenario_export_json_profile(av2_recording, tmp_path, monkeypatch):
    script = str(scenario_tutorial.EXPORT_SCRIPT)
    source, output = av2_recording[0].parent, tmp_path / "samples"
    config = tmp_path / "profile.json"
    profile = {"sample_rate_hz": 10, "history_steps": 30, "future_steps": 50}
    config.write_text(json.dumps(profile), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [script, str(source), str(output), "--config", str(config)])
    run_path(script, run_name="__main__")

    assert validate_manifests(output / "manifest.csv") == 1
    assert Scenario.load(output / "scene_0.tactics").time_range == (0, 8000)


def test_scenario_export_yaml_requires_pyyaml(tmp_path, monkeypatch, capsys):
    script = scenario_tutorial.EXPORT_SCRIPT
    config = tmp_path / "config.yaml"
    config.write_text("sample_rate_hz: 10")
    monkeypatch.setitem(sys.modules, "yaml", None)
    monkeypatch.setattr(sys, "argv", [str(script), ".", "output", "--config", str(config)])
    with pytest.raises(SystemExit) as error:
        run_path(str(script), run_name="__main__")
    assert error.value.code == 2
    assert "Install PyYAML" in capsys.readouterr().err


@pytest.mark.parametrize(
    "kind, template", [(Cyclist, "motorcycle"), (Pedestrian, "children_six_year_old")]
)
def test_restored_template_geometry(tmp_path, scene_format, kind, template):
    trajectory = Trajectory("AV", fps=10)
    trajectory.add_state(State(0, x=3, y=4, heading=math.pi / 4))
    original = kind("AV", type_=template, trajectory=trajectory)
    scene = _single_frame({"AV": original}, ego_id="AV")
    path = tmp_path / f"template.{scene_format}"
    scene.save(path)
    restored = Scenario.load(path).ego
    assert (restored.length, restored.width) == pytest.approx((original.length, original.width))
    if kind is Cyclist:
        assert restored.geometry.equals_exact(original.geometry, 1e-9)
        assert restored.get_pose(0).equals_exact(original.get_pose(0), 1e-9)
    else:
        assert restored.geometry == pytest.approx(original.geometry)
        assert restored.get_pose(0)[1] == pytest.approx(original.width / 2)


def test_batch_and_single_window_options_match(tmp_path):
    participants = {
        k: actor(k, frames=range(0, 400, 40), fps=25, x=x) for k, x in [(0, 0), ("0", 50)]
    }
    source = ScenarioBuilder(participants, road())
    options = dict(
        duration_s=0.2,
        fps=10,
        ego_id=0,
        groups={"both": [0, "0"]},
        target_ids=["0"],
        region=Region.bbox(12, 18, -3, 3),
        map_filter=MapFilter(mode="clip"),
        participant_filter=ParticipantFilter(max_count=2),
        max_gap_ms=0,
    )
    expected = source.build(start_time_ms=0, **options)
    window = next(source.windows(**options))
    source.export(tmp_path, workers=2, **options)
    for scene in (window, Scenario.load(tmp_path / "scene_0.tactics")):
        assert scene.time_range == expected.time_range
        assert scene.ego_id == expected.ego_id == 0
        assert scene.groups == expected.groups
        assert scene.target_ids == expected.target_ids
        assert scene.ego.trajectory.frames == expected.ego.trajectory.frames == [0]
        assert scene.map_.boundary == expected.map_.boundary
        assert scene.external_links == expected.external_links
        assert not scene.interpolated_frames


@pytest.mark.parametrize("workers", [1, 4])
def test_batch_freezes_role_and_filter_iterators(tmp_path, workers, scene_format):
    participants = {k: actor(k, frames=(0, 100, 200, 300)) for k in (0, "0", "01", "skip")}
    builder = ScenarioBuilder(participants)

    def options():
        return dict(
            duration_s=0.1,
            fps=10,
            target_ids=iter(["0"]),
            groups={"focus": iter([0, "0"])},
            participant_filter=ParticipantFilter(
                include_ids=iter(["01"]), exclude_ids=iter(["skip"]), types=iter(["vehicle"])
            ),
        )

    manifest = builder.export(tmp_path, workers=workers, format=scene_format, **options())
    assert validate_manifests(manifest) == 4
    for scene in builder.windows(**options()):
        loaded = Scenario.load(tmp_path / f"scene_{scene.time_range[0]}.{scene_format}")
        assert list(loaded.participants) == list(scene.participants) == [0, "0", "01"]
        assert loaded.target_ids == scene.target_ids == ["0"]
        assert loaded.groups == scene.groups == {"focus": [0, "0"]}
    with pytest.raises(ValueError, match="Duplicate"):
        list(builder.windows(duration_s=0.1, fps=10, target_ids=iter([0, 0])))


def test_callbacks_see_unfiltered_participants():
    participants = {k: actor(k) for k in (0, "0")}
    policy = ParticipantFilter(exclude_ids=iter(["0"]))

    def targets(local):
        assert list(local) == [0, "0"]
        local["0"].get_state(0).x = 100
        return [0]

    scene = _single_frame(participants, target_selector=targets, participant_filter=policy)
    assert scene.target_ids == [0]
    assert list(scene.participants) == [0]
    assert participants["0"].get_state(0).x == 0


@pytest.mark.parametrize(
    "mode, winner", [("any_frame", "enters"), ("all_frames", "near"), ("at_frame", "steady")]
)
def test_distance_ranking_uses_the_requested_frames(mode, winner):
    participants = {}
    for pid, positions in [
        ("enters", [50, 0]),
        ("near", [1.8, 1.8]),
        ("steady", [1.5, 2]),
        ("far", [50, 50]),
    ]:
        participant = actor(pid, frames=[0, 100])
        for state, x in zip(participant.trajectory.history_states.values(), positions):
            state.x = x
        participants[pid] = participant
    scene = ScenarioBuilder(participants).build(
        start_time_ms=0,
        duration_s=0.2,
        fps=10,
        region=Region.bbox(-1, 1, -1, 1),
        participant_filter=ParticipantFilter(
            buffer_m=1, selection_mode=mode, reference_time_ms=0, max_count=1
        ),
    )
    assert list(scene.participants) == [winner]


def test_spatial_filter_copies_only_retained_observations(monkeypatch):
    participants = {k: actor(k, x=k * 100) for k in (0, 1)}
    dropped = participants[1].get_state(0)

    def fail_copy(self, memo):
        raise AssertionError("A rejected state was copied")

    class DistantState(State):
        __deepcopy__ = fail_copy

    monkeypatch.setitem(participants[1].trajectory.history_states, 0, DistantState(0, x=dropped.x))
    scene = _single_frame(participants, region=Region.circle((0, 0), 5))
    assert list(scene.participants) == [0]
    scene.participants[0].get_state(0).x = 21
    assert participants[0].get_state(0).x == 0


@pytest.mark.parametrize("kind, label", [(Vehicle, "bus"), (Cyclist, "motorcycle")])
def test_subtype_selection_survives_reload(tmp_path, kind, label):
    selected = kind(1, type_=label, trajectory=actor(1).trajectory, length=4, width=2)
    scene = _single_frame(
        {0: actor(0), 1: selected}, participant_filter=ParticipantFilter(types=[label])
    )
    scene.save(tmp_path / "subtype.tactics")
    loaded = Scenario.load(tmp_path / "subtype.tactics")
    assert list(loaded.participants) == [1]
    assert loaded.participants[1].type_ == label


@pytest.mark.parametrize(
    "rate, duration, count",
    [(Fraction(30000, 1001), 1.001, 30), (np.float32(29.97), 100, 2997), (1 / 3, 3, 1)],
)
def test_builder_preserves_fractional_grid(tmp_path, rate, duration, count):
    scene = ScenarioBuilder({"AV": actor(frames=[0])}, time_range=(0, 100000)).build(
        start_time_ms=0, duration_s=duration, fps=rate
    )
    path = tmp_path / "grid.tactics"
    scene.save(path)
    assert Scenario.load(path).frames == [i * round(duration * 1000) // count for i in range(count)]


def test_large_diagnostics_in_manifest(tmp_path):
    # One missing-frame warning must exceed the default CSV field limit.
    key = "x" * 131_072
    builder = ScenarioBuilder({key: actor(key)}, time_range=(0, 100))
    manifest = builder.export(tmp_path, duration_s=0.2, fps=10)
    previous = csv.field_size_limit()
    assert manifest.stat().st_size > 131072
    assert validate_manifests(manifest) == 1
    with pytest.raises(ValueError, match="Overlapping"):
        validate_manifests(manifest, manifest)
    assert csv.field_size_limit() == previous


def test_visualization_preserves_polygon_holes_and_centerlines():
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    m = Map()
    m.add_area(Area("yard", box(0, 0, 10, 10).difference(box(4, 4, 6, 6))))
    m.add_lane(Lane("line", centerline=LineString([(0, 2), (10, 2)])))
    scene = _single_frame({"AV": actor()}, m)
    fig = Figure()
    canvas = FigureCanvasAgg(fig)
    ax = scene.visualize(ax=fig.subplots())
    canvas.draw()
    rgba = np.asarray(canvas.buffer_rgba())

    def pixel(x, y):
        col, row = np.rint(ax.transData.transform((x, y))).astype(int)
        return rgba[-row, col, 0]

    assert pixel(5, 5) > pixel(3, 5)
    assert ax.lines[0].get_ydata().tolist() == [2, 2]
