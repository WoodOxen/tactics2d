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
    QualityRules,
    Region,
    Scenario,
    ScenarioBuilder,
    ScenarioCatalog,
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
    assert any("Invalid outline" in text for text in json.loads(rows[0]["warnings"]))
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


def test_filter_ids_are_typed():
    b = ScenarioBuilder({1: actor(1), "1": actor("1")})
    options = dict(duration_s=0.1, fps=10, start_time_ms=0)
    s = b.build(**options, participant_filter=ParticipantFilter(exclude_ids=("1",)))
    assert list(s.participants) == [1]
    with pytest.raises(ValueError, match="Required participants"):
        b.build(**options, ego_id="AV", region=lambda participants: participants["AV"])


def _recorded_vehicle(key="AV", *, x=0):
    # At 10 Hz, every other frame coincides with a 25 Hz source observation.
    return actor(key, frames=range(0, 8000, 40), fps=25, x=x)


def test_quality_separates_grid_and_state_counts():
    people = {0: actor(0, frames=[0, 200], fps=5), "0": actor("0", frames=[100], fps=10)}
    s = ScenarioBuilder(people, time_range=(0, 350)).build(
        start_time_ms=0, duration_s=0.4, fps=20, ego_id=0
    )
    q = s.quality()
    assert (q.frames, q.observed_frames, q.interpolated_only_frames, q.empty_frames) == (8, 3, 2, 3)
    assert q.coverage == 5 / 8 and q.observed_coverage == 3 / 8
    assert (q.states, q.interpolated_states, q.ego_observed_frames) == (6, 3, 2)
    assert q.interpolation_fraction == 0.5
    assert q.lanes is q.outside_bounds_states is None
    assert q.complete_tracks == 0


def test_quality_map_counts_and_roundtrip(tmp_path):
    s = ScenarioBuilder(
        {"AV": _recorded_vehicle(x=13), 1: _recorded_vehicle(1, x=100)}, road()
    ).build(
        start_time_ms=0, duration_s=4, fps=10, region=Region.bbox(12, 18, -3, 3), target_ids=[1]
    )
    q = s.quality()
    assert (q.lanes, q.external_links, q.invalid_lane_outlines) == (1, 2, 0)
    assert q.outside_bounds_states == 40
    assert q.complete_tracks == 2 and q.ego_observed_frames is None
    s.save(tmp_path / "local.tactics")
    assert Scenario.load(tmp_path / "local.tactics").quality() == q


def _inspection_payload(path):
    html = path.read_text(encoding="utf-8")
    raw = html.split('<script id="scene" type="application/json">')[1].split("</script>")[0]
    return json.loads(raw)


def test_map_only_quality_and_inspection(tmp_path):
    source = Map()
    plaza = box(-3, -3, 3, 3).difference(box(-1, -1, 1, 1))
    source.add_area(Area("plaza", plaza))
    scene = Scenario("plaza", {}, source, (0, 200), fps=10)

    quality = scene.quality()
    assert quality.coverage == 0
    assert quality.interpolation_fraction is None
    assert not QualityRules(scope="all").evaluate(scene).accepted
    payload = _inspection_payload(scene.inspect_html(tmp_path / "plaza.html"))
    assert payload["actors"] == []
    assert payload["quality"]["empty_frames"] == 2
    assert payload["lines"] == [
        [list(xy) for xy in ring.coords] for ring in (plaza.exterior, *plaza.interiors)
    ]


def test_static_lifetime_in_quality_screening_and_inspection(tmp_path):
    wall = Obstacle("wall", static_time_range=(100, 300))
    wall.add_state(State(100, x=1, y=0))
    scene = Scenario("wall", {"wall": wall}, None, (0, 500), fps=10)
    assert scene.quality().observed_frames == 3
    result = QualityRules(scope="all", min_continuous_frames=3).evaluate(scene)
    assert result.accepted
    assert result.tracks[0].coverage == 3 / 5
    assert result.tracks[0].peak_speed_mps == 0
    payload = _inspection_payload(scene.inspect_html(tmp_path / "wall.html"))
    states = payload["actors"][0]["states"]
    assert [i for i, state in enumerate(states) if state] == [1, 2, 3]
    assert wall.trajectory.frames == [100]


def test_offline_inspection_escapes_labels_and_preserves_gaps(tmp_path):
    key = "</script><script>alert(1)</script>"
    s = ScenarioBuilder(
        {key: actor(key, frames=[0, 200], fps=5)}, recording_id=key, time_range=(0, 300)
    ).build(start_time_ms=0, duration_s=0.4, fps=10, ego_id=key, groups={"pair": [key]})
    path = s.inspect_html(tmp_path / "inspection.html")
    html = path.read_text(encoding="utf-8")
    assert key not in html
    payload = _inspection_payload(path)
    assert payload["name"] == s.id_
    entry = payload["actors"][0]
    assert entry["ego"] and entry["groups"] == ["pair"]
    assert entry["states"][1][-1] is True and entry["states"][3] is None
    assert payload["quality"]["empty_frames"] == 1
    with pytest.raises(ValueError, match="html"):
        s.inspect_html(tmp_path / "inspection.pt")


def test_export_metrics_and_limit(tmp_path):
    b = ScenarioBuilder({"AV": _recorded_vehicle()}, recording_id="metrics")
    manifest = b.export(tmp_path, duration_s=4, fps=10, limit=1, workers=2, ego_id="AV")
    with manifest.open() as stream:
        (row,) = csv.DictReader(stream)
    assert row["observed_frames"] == row["interpolated_only_frames"] == "20"
    assert row["empty_frames"] == "0"
    assert row["ego_observed_frames"] == "20"
    assert row["states"] == "40" and row["interpolated_states"] == "20"
    assert row["complete_tracks"] == "1" and row["lanes"] == ""
    assert int(row["sample_bytes"]) == (tmp_path / row["file"]).stat().st_size
    for limit in (False, 0, -1):
        with pytest.raises(ValueError, match="limit"):
            b.export(tmp_path / "bad", duration_s=4, fps=10, limit=limit)


def test_benchmark_cleans_up_and_verifies_loads(tmp_path, scene_format):
    from tactics2d.scenario import benchmark_export

    b = ScenarioBuilder({"AV": _recorded_vehicle()}, recording_id="A")
    keep = tmp_path / "keep"
    keep.touch()
    result = benchmark_export(
        b, directory=tmp_path, duration_s=4, fps=10, workers=2, format=scene_format
    )
    assert result.format == scene_format
    assert result.samples == 2 and result.sample_bytes > 0
    assert 0 <= result.load_p50_ms <= result.load_p95_ms
    assert result.interpolated_only_frames == 40 and result.empty_frames == 0
    assert result.samples_per_second > 0 and result.read_seconds > 0
    with pytest.raises(ValueError, match="Required"):
        benchmark_export(b, directory=tmp_path, duration_s=4, fps=10, ego_id="missing")
    assert list(tmp_path.iterdir()) == [keep]


def test_catalog_filter_and_portable_zip(tmp_path):
    from zipfile import ZipFile

    manifests = []
    for i, key in enumerate([0, "0"]):
        b = ScenarioBuilder({key: _recorded_vehicle(key)}, road(), recording_id=str(i))
        manifests.append(b.export(tmp_path / str(i), duration_s=4, fps=10, ego_id=key))
    catalog = ScenarioCatalog(*manifests)
    assert len(catalog) == 4
    assert [entry.ego_id for entry in catalog.search(ego_id=0)] == [0, 0]
    assert [entry.ego_id for entry in catalog.search(ego_id="0")] == ["0", "0"]
    assert not list(catalog.search(min_observed_coverage=0.51))
    assert not list(catalog.search(min_participants=2))
    with pytest.raises(ValueError, match="Overlapping"):
        ScenarioCatalog(*manifests, manifests[0])
    output = catalog.pack(tmp_path / "result.zip", require_lanes=True, min_observed_coverage=0.5)
    with pytest.raises(FileExistsError):
        catalog.pack(output)
    with ZipFile(output) as archive:
        assert len(archive.namelist()) == 5
        archive.extractall(tmp_path / "restored")
    restored = ScenarioCatalog(tmp_path / "restored/manifest.csv")
    assert [entry.load().ego_id for entry in restored.search()] == [0, 0, "0", "0"]
    assert len(list(restored.search(recording_id="1"))) == 2


def test_catalog_metadata_only_and_reject_unsafe_paths(tmp_path):
    b = ScenarioBuilder({"AV": _recorded_vehicle()}, recording_id="a")
    manifest = b.export(tmp_path, duration_s=4, fps=10)
    first = tmp_path / "scene_0.tactics"
    first.unlink()
    catalog = ScenarioCatalog(manifest)
    assert len(list(catalog.search())) == 2
    with pytest.raises(FileNotFoundError):
        catalog.pack(tmp_path / "missing.zip")
    assert not (tmp_path / "missing.zip").exists()
    with pytest.raises(ValueError, match="No matching"):
        catalog.pack(tmp_path / "empty.zip", require_lanes=True)
    assert not (tmp_path / "empty.zip").exists()
    manifest.write_text(manifest.read_text().replace("scene_0.tactics", "../sample.tactics"))
    with pytest.raises(ValueError, match="Unsafe"):
        ScenarioCatalog(manifest)


def test_catalog_rejects_stale_data(tmp_path):
    b = ScenarioBuilder({"AV": _recorded_vehicle()}, recording_id="a")
    manifest = b.export(tmp_path, duration_s=4, fps=10)
    catalog = ScenarioCatalog(manifest)
    b.build(start_time_ms=4000, duration_s=4, fps=10).save(tmp_path / "scene_0.tactics")
    with pytest.raises(ValueError, match="mismatch"):
        catalog.pack(tmp_path / "stale.zip")
    assert not (tmp_path / "stale.zip").exists()


def test_sumo_example_front_bumper_and_typed_ids():
    commands = run_path(str(Path(__file__).parents[1] / "docs/tutorial/replay_scenario.py"))[
        "commands"
    ]
    actors = {1: _recorded_vehicle(1), "1": _recorded_vehicle("1")}
    actors["1"].get_state(0).heading = math.pi / 2
    scene = ScenarioBuilder(actors).build(start_time_ms=0, duration_s=4, fps=10)
    tracks = commands(scene, [[1, "west", 0], ["1", "north", 1]], (10, 20))
    assert tracks[1][2][0] == pytest.approx((12, 20, 90, 1))
    assert tracks["1"][2][0] == pytest.approx((10, 22, 0, 1))
    with pytest.raises(ValueError, match="duplicate"):
        commands(scene, [[1, "west", 0], [1, "north", 0]], (0, 0))
    with pytest.raises(ValueError, match="lane"):
        commands(scene, [[1, "west", False]], (0, 0))
    scene.participants[1].get_state(0).heading = None
    with pytest.raises(ValueError, match="heading"):
        commands(scene, [[1, "west", 0]], (0, 0))


def test_target_screening_separates_typed_ids_observations_and_gaps():
    people = {0: actor(0, frames=[0, 100, 300], fps=10), "0": actor("0", frames=[0, 200], fps=5)}
    scene = ScenarioBuilder(people).build(
        start_time_ms=0, duration_s=0.4, fps=10, target_ids=["0", 0], ego_id=0
    )
    rules = QualityRules(min_coverage=0.75, min_observed_coverage=0.75, min_continuous_frames=3)
    first, second = rules.evaluate(scene).tracks
    assert first.participant_id == "0" and second.participant_id == 0
    assert first.coverage == second.coverage == 0.75
    assert first.failures == ("min_observed_coverage",)
    assert second.failures == ("min_continuous_frames",)
    assert first.peak_accel_mps2 == pytest.approx(0)
    assert second.peak_accel_mps2 is None
    assert not QualityRules(scope="ego", max_accel_mps2=10).evaluate(scene).accepted
    scene.set_targets([])
    missing = rules.evaluate(scene)
    assert missing.missing_role == "targets" and not missing.accepted


def test_proximity_requires_same_pair_and_continuity():
    people = {
        "AV": _recorded_vehicle(),
        1: actor(1, frames=[0, 100], x=2),
        "1": actor("1", frames=[200, 300], x=2),
    }
    scene = ScenarioBuilder(people).build(start_time_ms=0, duration_s=0.4, fps=10, ego_id="AV")
    result = QualityRules(scope="ego", proximity_m=2.01, min_proximity_frames=3).evaluate(scene)
    assert not result.accepted
    assert result.tracks[0].proximity_frames == 2
    assert result.tracks[0].failures == ("min_proximity_frames",)
    assert (
        QualityRules(scope="all", proximity_m=2.01, min_proximity_frames=2).evaluate(scene).accepted
    )


def test_lane_coverage_and_motion_checks():
    scene = ScenarioBuilder({"AV": actor(frames=[0, 100, 200], fps=10)}, road()).build(
        start_time_ms=0, duration_s=0.3, fps=10, ego_id="AV"
    )
    scene.ego.get_state(0).y = 2
    scene.ego.get_state(100).x = 10
    scene.ego.get_state(200).y = 3
    rules = QualityRules(scope="ego", min_lane_fraction=0.8, max_speed_mps=90, max_accel_mps2=10)
    track = rules.evaluate(scene).tracks[0]
    assert track.lane_fraction == pytest.approx(2 / 3)
    assert track.peak_speed_mps > 100 and track.peak_accel_mps2 > 1000
    assert set(track.failures) == {"min_lane_fraction", "max_speed_mps", "max_accel_mps2"}
    scene.map_ = None
    track = rules.evaluate(scene).tracks[0]
    assert track.lane_fraction is None and "min_lane_fraction" in track.failures


@pytest.mark.parametrize(
    "settings",
    [
        dict(scope="nearest"),
        dict(min_coverage=True),
        dict(max_speed_mps=float("nan")),
        dict(min_continuous_frames=1.5),
        dict(min_observed_coverage=1.1),
        dict(min_lane_fraction=-0.1),
        dict(proximity_m=5),
        dict(min_proximity_frames=1),
    ],
)
def test_invalid_screening(settings):
    with pytest.raises(ValueError):
        QualityRules(**settings)


def test_export_audits_rejections_without_shifting_windows(tmp_path):
    builder = ScenarioBuilder({0: actor(0, frames=[0, 200, 300, 400, 500], fps=10)})
    options = dict(
        duration_s=0.2,
        fps=10,
        ego_id=0,
        workers=2,
        quality_rules=QualityRules(scope="ego", min_coverage=1),
    )
    manifest = builder.export(tmp_path / "batch", **options)
    assert validate_manifests(manifest) == 2
    assert [e.start_ms for e in ScenarioCatalog(manifest).search()] == [200, 400]
    decisions = [
        json.loads(line) for line in (manifest.parent / "screening.jsonl").read_text().splitlines()
    ]
    assert [d["accepted"] for d in decisions] == [False, True, True]
    assert decisions[0]["tracks"][0]["participant_id"] == 0
    assert not (manifest.parent / "scene_0.tactics").exists()
    with pytest.raises(ValueError, match="All windows"):
        builder.export(tmp_path / "empty", limit=1, **options)
    assert [f.name for f in (tmp_path / "empty").iterdir()] == ["screening.jsonl"]


def test_window_index_respects_source_order_stride_and_boundary():
    people = {
        1: actor(1, frames=[100, 200, 300]),
        "1": actor("1", frames=[0, 100, 300, 400]),
        0: actor(0, frames=[200]),
        "AV": actor("AV", frames=[0, 400]),
    }
    builder = ScenarioBuilder(people)
    windows = list(builder.windows(duration_s=0.2, stride_s=0.3, fps=10, max_gap_ms=500))
    assert len(windows) == 2
    for scene in windows:
        expected = builder.build(
            start_time_ms=scene.time_range[0], duration_s=0.2, fps=10, max_gap_ms=500
        )
        assert list(scene.participants) == list(expected.participants) == [1, "1", "AV"]
        for pid, p in scene.participants.items():
            assert p.trajectory.frames == expected.participants[pid].trajectory.frames
        assert scene.interpolated_frames == expected.interpolated_frames


def test_process_export_preserves_content_and_audit(tmp_path):
    p = actor("AV", frames=[0, 100, 300, 400, 500], fps=10)
    builder = ScenarioBuilder({"AV": p, 0: actor(0, frames=range(0, 600, 100), fps=10)}, road())
    options = dict(
        duration_s=0.2,
        fps=10,
        target_ids=["AV"],
        quality_rules=QualityRules(min_coverage=1, min_lane_fraction=1),
    )
    expected = builder.export(tmp_path / "serial", **options)
    actual = builder.export(tmp_path / "pool", backend="process", workers=2, **options)
    assert [entry.start_ms for entry in ScenarioCatalog(actual).search()] == [0, 400]
    for name in ("manifest.csv", "screening.jsonl", "scene_0.tactics", "scene_400.tactics"):
        assert (actual.parent / name).read_bytes() == (expected.parent / name).read_bytes()
    with pytest.raises(ValueError, match="Required"):
        builder.export(
            tmp_path / "broken", backend="process", workers=2, ego_id="missing", **options
        )
    assert not (tmp_path / "broken" / "manifest.csv").exists()


def test_ordered_batch_reads_and_metrics(tmp_path):
    from tactics2d.scenario import benchmark_export

    builder = ScenarioBuilder({"AV": _recorded_vehicle()})
    catalog = ScenarioCatalog(builder.export(tmp_path / "all", duration_s=1, fps=10, limit=5))
    for workers in (1, 2):
        batches = list(catalog.iter_batches(2, workers=workers, min_observed_coverage=0.5))
        assert [len(batch) for batch in batches] == [2, 2, 1]
        assert [s.time_range[0] for batch in batches for s in batch] == list(range(0, 5000, 1000))
        assert not list(catalog.iter_batches(2, workers=workers, require_lanes=True))
    with pytest.raises(ValueError, match="batch_size"):
        list(catalog.iter_batches(False))
    with pytest.raises(ValueError, match="workers"):
        list(catalog.iter_batches(2, workers=0))
    with pytest.raises(ValueError, match="backend"):
        builder.export(tmp_path / "bad", duration_s=4, fps=10, backend="invalid")
    bench = benchmark_export(builder, duration_s=4, fps=10, batch_size=2, read_workers=2)
    assert bench.batch_read_seconds > 0 and bench.batch_samples_per_second > 0
    assert bench.bytes_per_sample == bench.sample_bytes / 2
    (tmp_path / "all" / "scene_2000.tactics").unlink()
    with pytest.raises(FileNotFoundError):
        list(catalog.iter_batches(2, workers=2))


def test_compression_preserves_schema_and_rejects_invalid_levels(tmp_path):
    builder = ScenarioBuilder({"AV": _recorded_vehicle()})
    for level in [0, 1, 9, None]:
        builder.export(
            tmp_path / str(level), duration_s=4, fps=10, limit=1, compression_level=level
        )

    def payload(level):
        return (tmp_path / str(level) / "scene_0.tactics").read_bytes()

    assert payload(None) == payload(9)
    assert gzip.decompress(payload(0)) == gzip.decompress(payload(1)) == gzip.decompress(payload(9))
    assert len(payload(0)) > len(payload(9))
    for value in (-1, True, 3.5, 10):
        with pytest.raises(ValueError, match="compression_level"):
            builder.export(tmp_path / "bad", duration_s=4, fps=10, compression_level=value)
    with pytest.raises(ValueError, match="compression_level"):
        builder.export(tmp_path / "bad", duration_s=4, fps=10, format="pt", compression_level=1)
    assert not (tmp_path / "bad").exists()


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
def test_scenario_screening_example(av2_recording, tmp_path):
    examples = run_path(str(scenario_tutorial.EXPORT_SCRIPT))
    builder = examples["parse_av2"](*av2_recording)
    reports = list(examples["screen_windows"](builder, tmp_path))
    assert [key for key, _ in reports] == ["av2/tracks:0:4000", "av2/tracks:4000:8000"]
    assert all(quality.ego_observed_frames == 40 for _, quality in reports)
    assert len((tmp_path / "screening.jsonl").read_text().splitlines()) == 2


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


@pytest.mark.parametrize("changed", ["targets", "coverage", "lanes", "fps"])
def test_stale_catalog_rejected_across_readers(tmp_path, changed):
    b = ScenarioBuilder({1: _recorded_vehicle(1), "1": _recorded_vehicle("1")}, road())
    manifest = b.export(tmp_path, duration_s=4, fps=10, target_ids=[1], limit=1)
    path = tmp_path / "scene_0.tactics"
    scene = Scenario.load(path)
    if changed == "targets":
        scene.set_targets(["1"])
    elif changed == "coverage":
        scene.interpolated_frames = {pid: scene.frames[1:] for pid in scene.participants}
    elif changed == "lanes":
        scene.map_ = None
    else:
        with manifest.open(newline="") as stream:
            row = next(csv.DictReader(stream))
        row["fps"] = "20"
        with manifest.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)
    scene.save(path)
    catalog = ScenarioCatalog(manifest)
    filters = dict(min_observed_coverage=0.5, require_lanes=True)
    entry = next(catalog.search(**filters))
    for action in (
        entry.load,
        lambda: next(catalog.iter_batches(1, workers=2, **filters)),
        lambda: catalog.pack(tmp_path / "bad.zip", **filters),
    ):
        with pytest.raises(ValueError, match="mismatch|Stale quality"):
            action()
    assert not (tmp_path / "bad.zip").exists()


def test_process_worker_requires_initializer(monkeypatch):
    from tactics2d.scenario import batch

    monkeypatch.setattr(batch, "_worker_function", None)
    with pytest.raises(RuntimeError, match="initialized"):
        batch._process(None)


def test_process_roi_matches_inline(tmp_path):
    b = ScenarioBuilder({"AV": _recorded_vehicle()}, road())
    options = dict(duration_s=4, fps=10, region=box(0, -5, 20, 5), ego_id="AV")
    inline = b.export(tmp_path / "inline", **options)
    pool = b.export(tmp_path / "pool", **options, backend="process", workers=2)
    assert inline.read_bytes() == pool.read_bytes()
    for entry in ScenarioCatalog(pool).search():
        assert entry.path.read_bytes() == (inline.parent / entry.path.name).read_bytes()


def test_batch_failure_cancels_queued_work():
    from concurrent.futures import Future
    from unittest.mock import Mock

    from tactics2d.scenario.batch import _ordered

    pending = [Future() for _ in range(4)]
    pending[0].set_exception(ValueError("bad window"))
    pool = Mock()
    pool.submit.side_effect = pending
    with pytest.raises(ValueError, match="bad window"):
        list(_ordered(pool, str, range(8), workers=2))
    assert pool.submit.call_count == 4
    assert all(job.cancelled() for job in pending[1:])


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
    from tactics2d.scenario import benchmark_export

    # One missing-frame warning must exceed the default CSV field limit.
    key = "x" * 131_072
    builder = ScenarioBuilder({key: actor(key)}, time_range=(0, 100))
    manifest = builder.export(tmp_path, duration_s=0.2, fps=10)
    previous = csv.field_size_limit()
    assert manifest.stat().st_size > 131072
    assert validate_manifests(manifest) == 1
    with pytest.raises(ValueError, match="Overlapping"):
        validate_manifests(manifest, manifest)
    catalog = ScenarioCatalog(manifest)
    assert len(catalog) == 1
    assert len(list(catalog.iter_batches(1))) == 1
    archive = tmp_path / "large.zip"
    assert catalog.pack(archive) == archive
    result = benchmark_export(builder, duration_s=0.2, fps=10, batch_size=1)
    assert result.samples == 1
    assert csv.field_size_limit() == previous


def test_centerline_only_lane_screening_and_inspection(tmp_path):
    m = Map()
    m.add_lane(Lane("line", centerline=LineString([(0, 0), (10, 0)])))
    scene = ScenarioBuilder({"AV": _recorded_vehicle()}, m).build(
        start_time_ms=0, duration_s=0.4, fps=10, ego_id="AV"
    )
    decision = QualityRules(scope="ego", min_lane_fraction=0.5).evaluate(scene)
    assert not decision.accepted
    assert decision.tracks[0].lane_fraction is None
    assert decision.tracks[0].failures == ("min_lane_fraction",)

    report = scene.inspect_html(tmp_path / "centerline.html")
    payload = _inspection_payload(report)
    assert payload["lanes"] == []
    assert payload["lines"] == [[[0.0, 0.0], [10.0, 0.0]]]


def test_roadline_only_and_empty_map_bounds_quality(tmp_path):
    roadline_map = Map()
    roadline_map.add_roadline(RoadLine(1, LineString([(0, 0), (10, 0)])))
    scene = ScenarioBuilder(
        {"inside": _recorded_vehicle("inside", x=5), "out": _recorded_vehicle("out", x=25)},
        roadline_map,
    ).build(start_time_ms=0, duration_s=0.4, fps=10)
    q = scene.quality()
    assert q.lanes == 0
    assert q.outside_bounds_states == 4
    path = tmp_path / "roadline.tactics"
    scene.save(path)
    assert Scenario.load(path).quality() == q

    empty_scene = ScenarioBuilder({"AV": _recorded_vehicle("AV", x=25)}, Map()).build(
        start_time_ms=0, duration_s=0.4, fps=10
    )
    assert empty_scene.quality().outside_bounds_states is None
    empty_path = tmp_path / "empty.tactics"
    empty_scene.save(empty_path)
    assert Scenario.load(empty_path).quality().outside_bounds_states is None

    bounded = Map()
    bounded.set_boundary((0, 10, -5, 5))
    bounded_scene = ScenarioBuilder({"AV": _recorded_vehicle("AV", x=25)}, bounded).build(
        start_time_ms=0, duration_s=0.4, fps=10
    )
    assert bounded_scene.quality().outside_bounds_states == 4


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
