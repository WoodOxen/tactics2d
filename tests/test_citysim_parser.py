# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""CitySim trajectory parsing, map calibration, preview and catalog tests."""

import csv
import json
import math
import re
from pathlib import Path

import polars as pl
import pytest

from tactics2d.dataset_parser import CitySimCatalog, CitySimParser, TrajectoryParseResult
from tactics2d.display.renderers.web.preview import load_dataset_preview_scene
from tactics2d.scenario import Scenario, ScenarioBuilder
from tactics2d.traffic import ScenarioReplay
from tools.citysim.build_catalog import build, raw_issues

pytestmark = pytest.mark.dataset_parser

BOX_FT = (0, 0, 10, 0, 10, 5, 0, 5)


def _write_recording(folder, frames, gps=None, *, speed=25):
    file = folder / "recording.csv"
    header = ["carId", "frameNum", "carCenterXft", "carCenterYft", "course", "speed"]
    header += [f"boundingBox{i}{axis}ft" for i in range(1, 5) for axis in "XY"]
    if gps is not None:
        header += ["carCenterLon", "carCenterLat"]
    with file.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        for i, frame in enumerate(frames):
            position = () if gps is None else gps[i]
            writer.writerow([7, frame, 10, 20, 90, speed, *BOX_FT, *position])
    return file.name


def _append_sample(source, car_id, frame, *, center_ft=(10, 20), gps=(), speed_mph=25):
    with source.open("a", newline="") as stream:
        csv.writer(stream).writerow([car_id, frame, *center_ft, 90, speed_mph, *BOX_FT, *gps])


def _write_config(folder, **calibration):
    path = folder / "citysim.json"
    path.write_text(json.dumps(dict(fps=30, target_fps=10, **calibration)))
    return path


@pytest.fixture
def collected_frames(monkeypatch):
    """Expose the results of lazy queries before later filtering can hide a full scan."""
    collect = pl.LazyFrame.collect
    frames = []

    def capture(query, *args, **kwargs):
        data = collect(query, *args, **kwargs)
        frames.append(data)
        return data

    monkeypatch.setattr(pl.LazyFrame, "collect", capture)
    return frames


@pytest.fixture
def road(tmp_path):
    path = tmp_path / "site.xodr"
    path.write_text(
        """<OpenDRIVE>
    <header revMajor="1" revMinor="4" name="test" version="1" north="10" south="-10" east="20" west="0">
      <geoReference>+proj=utm +zone=17 +datum=WGS84 +units=m +geoidgrids=unused +vunits=m</geoReference>
    </header>
    <road name="road" length="20" id="0" junction="-1">
      <planView><geometry s="0" x="500000" y="0" hdg="0" length="20"><line/></geometry></planView>
      <lanes><laneSection s="0">
        <center><lane id="0" type="none" level="false"/></center>
        <right><lane id="-1" type="driving" level="false">
          <width sOffset="0" a="4" b="0" c="0" d="0"/>
        </lane></right>
      </laneSection></lanes>
    </road></OpenDRIVE>"""
    )
    return path


@pytest.mark.parametrize(
    "options,stamps",
    [
        ({}, [33, 100, 133, 300]),
        ({"fps": 10}, [100, 300, 400, 900]),
        ({"target_fps": 10}, [100, 300]),
    ],
)
def test_clock_and_units(tmp_path, options, stamps):
    file = _write_recording(tmp_path, [9, 3, 1, 4])
    parser = CitySimParser(**options)
    agents, interval = parser.parse_trajectory(file, tmp_path, ids=["7"])
    assert interval == parser.get_time_range(file, tmp_path) == (stamps[0], stamps[-1])
    track = agents[7].trajectory
    assert track.frames == stamps
    assert track.fps == parser.target_fps
    state = track.initial_state
    assert (state.x, state.y, state.heading, state.speed) == pytest.approx(
        (3.048, 6.096, math.pi / 2, 11.176)
    )
    assert parser.parse_trajectory(file, tmp_path, (100, 100))[1] == (100, 100)
    assert parser.parse_trajectory(file, tmp_path, (101, 102)) == ({}, (math.inf, -math.inf))
    assert parser.parse_trajectory(file, tmp_path, ids=[]) == ({}, (math.inf, -math.inf))


def test_citysim_clock_survives_windows_and_reload(tmp_path):
    file = _write_recording(tmp_path, range(1, 7))
    participants = CitySimParser().parse_trajectory(file, tmp_path).participants
    builder = ScenarioBuilder(participants)
    options = dict(duration_s=0.1, fps=30, ego_id=7, max_gap_ms=0)
    first, second = builder.windows(**options)
    assert first.frames == first.ego.trajectory.frames == [33, 66, 100]
    assert second.frames == second.ego.trajectory.frames == [133, 166, 200]

    # Frame 3 is at 100 ms, even though rounding from 33 ms would give 99 ms.
    shorter = ScenarioBuilder(participants, time_range=(33, 99))
    assert list(shorter.windows(**options)) == []
    shifted = builder.build(start_time_ms=34, **options)
    assert shifted.frames == [34, 67, 100]
    assert shifted.ego.trajectory.frames == [100]

    path = tmp_path / "clock.tactics"
    first.save(path)
    restored = Scenario.load(path)
    assert restored.frames == first.frames
    replay = ScenarioReplay(restored)
    for _ in restored.frames[1:]:
        replay.update()
    for track in (restored.ego.trajectory, replay.agent.trajectory):
        assert track.resample(restored.time_range, 30, max_gap_ms=0).frames == first.frames


@pytest.mark.parametrize("ids", [["7"], []])
def test_citysim_filters_before_collecting_tracks(tmp_path, collected_frames, ids):
    file = _write_recording(tmp_path, range(10))
    _append_sample(tmp_path / file, 8, 3)

    parser = CitySimParser(target_fps=10)
    result = parser.parse_trajectory(file, tmp_path, time_range=(100, 200), ids=ids)
    source = next(frame for frame in collected_frames if "carCenterXft" in frame)
    assert source.select("carId", "frameNum").rows() == ([(7, 3), (7, 6)] if ids else [])
    assert list(result.participants) == [int(i) for i in ids]


def test_citysim_filters_before_measuring_first_box(tmp_path):
    path = tmp_path / "vehicles.csv"
    path.write_text(
        "carId,frameNum,carCenterXft,carCenterYft,heading,course,speed,"
        "boundingBox1Xft,boundingBox1Yft,boundingBox2Xft,boundingBox2Yft,"
        "boundingBox3Xft,boundingBox3Yft,boundingBox4Xft,boundingBox4Yft\n"
        "7,0,0,0,270,0,0,0,0,20,0,20,8,0,8\n"
        "7,1,10,5,180,90,20,0,0,12,0,12,6,0,6\n"
        "8,1,10,5,180,90,20,0,0,12,0,12,6,0,6\n"
        "7,2,10,6,180,90,20,0,0,20,0,20,8,0,8\n"
    )
    parser = CitySimParser()
    result = parser.parse_trajectory(path.name, tmp_path, time_range=(33, 66), ids=["7"])
    assert isinstance(result, TrajectoryParseResult)
    assert result.time_range == (33, 66)
    assert list(result.participants) == [7]
    actor = result.participants[7]
    assert (actor.length, actor.width) == pytest.approx((12 * 0.3048, 6 * 0.3048))
    assert not actor.trajectory.stable_freq
    state = actor.trajectory.initial_state
    assert state.location == pytest.approx((3.048, 1.524))
    assert state.heading == pytest.approx(math.pi / 2)
    # 20 miles per hour, expressed using the international mile in meters.
    assert state.speed == pytest.approx(20 * 1609.344 / 3600)
    assert state.velocity == pytest.approx((0, 8.9408))
    for invalid in (True, 7.9):
        with pytest.raises(ValueError, match="ID"):
            parser.parse_trajectory(path.name, tmp_path, ids=[invalid])
    assert parser.get_time_range(path.name, tmp_path) == (0, 66)
    assert parser.parse_trajectory(path.name, tmp_path, (34, 65)) == ({}, (math.inf, -math.inf))


@pytest.mark.parametrize(
    "frames,reason", [([1, 1], "Duplicate"), ([1.5], "frameNum"), ([-1], "frameNum")]
)
def test_invalid_samples(tmp_path, frames, reason):
    file = _write_recording(tmp_path, frames)
    with pytest.raises(ValueError, match=reason):
        CitySimParser().parse_trajectory(file, tmp_path)


def test_no_samples_on_grid(tmp_path):
    file = _write_recording(tmp_path, [1, 2])
    parser = CitySimParser(target_fps=10)
    result = parser.parse_trajectory(file, tmp_path)
    assert isinstance(result, TrajectoryParseResult)
    assert result.participants == {}
    assert result.time_range == parser.get_time_range(file, tmp_path) == (math.inf, -math.inf)


def test_time_range_validates_frames_and_projected_samples(tmp_path, road):
    options = dict(xodr_file=road, course_axis_deg=90, target_fps=10)
    parser = CitySimParser(**options, skip_missing_gps=True)
    file = _write_recording(tmp_path, [0, 3], [(-1, -1), (-1, -1)])
    assert parser.get_time_range(file, tmp_path) == (math.inf, -math.inf)
    with pytest.raises(ValueError, match="2 missing GPS positions"):
        CitySimParser(**options).get_time_range(file, tmp_path)
    file = _write_recording(tmp_path, [0, 3], [(-81, 0), (-81, 91)])
    with pytest.raises(ValueError, match="Invalid CitySim GPS"):
        parser.get_time_range(file, tmp_path)
    file = _write_recording(tmp_path, [0, 1.5], [(-81, 0), (-1, -1)])
    with pytest.raises(ValueError, match="frameNum"):
        parser.get_time_range(file, tmp_path)


@pytest.mark.parametrize(
    "options",
    [
        {"fps": 25},
        {"fps": 10, "target_fps": 30},
        {"xodr_file": "test.xodr"},
        {"offset_m": (1, 0)},
        {"offset_m": (math.inf, 0)},
        {"course_axis_deg": 90},
    ],
)
def test_reject_invalid_options(options):
    with pytest.raises(ValueError):
        CitySimParser(**options)


def test_projection_preserves_gap_and_skips_only_sentinel(tmp_path, road, caplog):
    file = _write_recording(tmp_path, [0, 3, 6, 9], [(-1, -1), (-81, 0), (-1, -1), (-81, 0)])
    options = dict(xodr_file=road, course_axis_deg=180, offset_m=(1.5, -2), target_fps=10)
    with pytest.raises(ValueError, match="missing GPS"):
        CitySimParser(**options).parse_trajectory(file, tmp_path)
    parser = CitySimParser(**options, skip_missing_gps=True)
    agents, interval = parser.parse_trajectory(file, tmp_path)
    assert "Skipping 2" in caplog.text
    assert interval == parser.get_time_range(file, tmp_path) == (100, 300)
    assert agents[7].trajectory.frames == [100, 300]
    state = agents[7].get_state(100)
    assert (state.x, state.y, state.heading) == pytest.approx((500001.5, -2, math.pi / 2), abs=1e-7)
    file = _write_recording(tmp_path, [0], [(-81, 91)])
    with pytest.raises(ValueError, match="Invalid CitySim GPS"):
        parser.parse_trajectory(file, tmp_path)


@pytest.fixture
def late_gps_recording(tmp_path, road):
    gps = [(-1, -1)] * 2000 + [(-80.99999, -0.00001)] * 120
    source = tmp_path / _write_recording(tmp_path, range(len(gps)), gps=gps, speed=0)
    config = _write_config(tmp_path, xodr_file=road.name, course_axis_deg=90, skip_missing_gps=True)
    return source, config


def test_projection_after_integer_gps_sentinels(late_gps_recording):
    source, config = late_gps_recording
    parser = CitySimParser.from_config(config)
    assert parser.get_time_range(source.name, source.parent) == (66700, 70600)
    result = parser.parse_trajectory(source.name, source.parent)
    track = result.participants[7].trajectory
    assert track.frames == list(range(66700, 70700, 100))
    assert track.initial_state.location == pytest.approx((500001.113, -1.105), abs=0.001)


def test_projection_requires_metric_reference_and_gps(tmp_path, road):
    parser = CitySimParser(xodr_file=road, course_axis_deg=90)
    (tmp_path / "partial.csv").write_text("frameNum,carCenterLon\n1,-81\n")
    with pytest.raises(ValueError, match="carCenterLat"):
        parser.get_time_range("partial.csv", tmp_path)
    file = _write_recording(tmp_path, [0])
    with pytest.raises(ValueError, match="carCenter"):
        parser.parse_trajectory(file, tmp_path)
    file = _write_recording(tmp_path, [0], [(-81, 0)])
    road.write_text(road.read_text().replace("+units=m", "+units=ft"))
    with pytest.raises(ValueError, match="metric"):
        parser.parse_trajectory(file, tmp_path)


@pytest.mark.parametrize("guide", ["browser_frontend.md", "browser_frontend.zh.md"])
def test_preview_with_documented_downsampling_config(tmp_path, guide):
    tutorial = Path(__file__).resolve().parents[1] / "docs" / "tutorial" / guide
    markdown = tutorial.read_text(encoding="utf-8")
    (example,) = re.findall(r'`(\{[^{}`]*"target_fps"[^{}`]*\})`', markdown)
    (tmp_path / "citysim.json").write_text(example, encoding="utf-8")
    file = _write_recording(tmp_path, range(1, 10))

    scene = load_dataset_preview_scene("CitySim", tmp_path, file, frames=3)

    assert scene.frame_ids == [100, 200, 300]


def test_preview_rejects_empty_grid(tmp_path):
    file = _write_recording(tmp_path, [1, 2])
    _write_config(tmp_path)
    with pytest.raises(ValueError, match="No CitySim frames"):
        load_dataset_preview_scene("CitySim", tmp_path, file, frames=2)


@pytest.mark.parametrize("projected", [False, True])
def test_preview_start_collects_only_time_summary(tmp_path, road, collected_frames, projected):
    if projected:
        _write_config(tmp_path, xodr_file=road.name, course_axis_deg=90, skip_missing_gps=True)
        gps = [(-81, 0), (-1, -1), (-81, 91), (-81, 0), (-81, 0)]
    else:
        _write_config(tmp_path)
        gps = None
    file = _write_recording(tmp_path, [12, 0, 1, 6, 3], gps)
    scene = load_dataset_preview_scene("CitySim", tmp_path, file, frames=1)
    assert scene.frame_ids == ([100] if projected else [0])
    assert collected_frames[0].height == 1


def test_preview_uses_sibling_clock_and_calibrated_map(tmp_path, road):
    orjson = pytest.importorskip("orjson")
    file = _write_recording(tmp_path, [3, 6, 9], [(-81, 0)] * 3)
    _write_config(tmp_path, xodr_file=road.name, course_axis_deg=0)
    scene = load_dataset_preview_scene("CitySim", tmp_path, file, frames=2)
    assert scene.frame_ids == [100, 200]
    assert scene.map_.lanes
    assert scene.participants[7].get_state(100).heading == pytest.approx(-math.pi / 2)
    orjson.dumps(scene.sensor_for_frame(100))
    path = _write_config(tmp_path, xodr_file="../site.xodr", course_axis_deg=0)
    with pytest.raises(ValueError, match="sibling"):
        CitySimParser.from_config(path)


def _write_local_lanes(folder, *, with_graph=False):
    axes = dict(site=folder.name, unit="m", axis="image X right, Y down")
    square = [[0, 0], [10, 0], [10, 10], [0, 10]]
    regions = dict(axes, polygons=[dict(xy=square)])
    (folder / "lane_regions.json").write_text(json.dumps(regions))
    if with_graph:
        (folder / "lane_graph.json").write_text(json.dumps(dict(axes, lanes=[])))


def _write_catalog_inputs(folder, frames=range(120), *, road=None, speed=0):
    """Write a 30 Hz recording with a 10 Hz local or projected configuration."""
    if road is None:
        gps = None
        config = _write_config(folder)
    else:
        gps = [(-81, 0)] * len(frames)
        config = _write_config(folder, xodr_file=road.name, course_axis_deg=90, offset_m=[1, -2])
    return folder / _write_recording(folder, frames, gps, speed=speed), config


def test_catalog_gates_flagged_windows_and_preserves_clock(tmp_path):
    source, config = _write_catalog_inputs(tmp_path, range(240))
    _write_local_lanes(tmp_path)
    _append_sample(source, 8, 126, speed_mph=180)  # Above 70 m/s in the second window.
    output = tmp_path / "index"
    build(source, config, output)
    name = source.name
    source.rename(output / "catalog/tracks/CitySim" / tmp_path.name / name)
    catalog = CitySimCatalog(output)
    assert catalog.windows(name, mode="local") == [0]
    assert catalog.windows(name, mode="local", quality="AB") == [0]
    with pytest.raises(ValueError, match="Unavailable"):
        catalog.windows(name)
    with pytest.raises(ValueError, match="No eligible"):
        catalog.load_window(name, 4000, mode="local")
    agents, ids, road = catalog.load_window(name, 4000, mode="local", quality="all")
    assert ids == (7,) and road is None
    assert agents[7].trajectory.frames == list(range(4000, 8000, 100))

    # A different recording can have the same name, timestamps and target IDs.
    other = tmp_path / _write_recording(tmp_path, range(240))
    with pytest.raises(ValueError, match="checksum"):
        catalog.load_window(name, 0, mode="local", source=other)


def test_catalog_loads_v4_projected_window(tmp_path, road):
    source, config = _write_catalog_inputs(tmp_path, road=road)
    output = tmp_path / "index"
    build(source, config, output)
    # V4 and V5 share the projected window format.
    manifest = output / "manifest.json"
    data = json.loads(manifest.read_text())
    assert data["version"] == "5.0"
    data["version"] = "4.0"
    manifest.write_text(json.dumps(data))
    agents, ids, asset = CitySimCatalog(output).load_window(source.name, 0, source=source)
    assert ids == (7,) and asset == output / "catalog/CitySim" / tmp_path.name / road.name
    # Longitude -81 on the UTM zone 17 central meridian, plus the configured offset.
    assert agents[7].get_state(0).location == pytest.approx((500001, -2), abs=1e-5)


def test_catalog_after_integer_gps_sentinels(tmp_path, late_gps_recording):
    source, config = late_gps_recording
    issues = list(raw_issues(source, CitySimParser.from_config(config)))
    assert issues == [(i * 1000 // 30, 7, "missing_gps") for i in range(2000)]
    output = tmp_path / "index"
    build(source, config, output)
    assert CitySimCatalog(output).windows(source.name) == [66700]


@pytest.mark.parametrize("projected", [False, True])
def test_catalog_parent_relative_config_matches_absolute(tmp_path, monkeypatch, road, projected):
    site = tmp_path / "TestSite"
    work = site / "work"
    work.mkdir(parents=True)
    xodr = road.rename(site / road.name) if projected else None
    source, config = _write_catalog_inputs(site, road=xodr)
    monkeypatch.chdir(work)
    build(source, config, work / "absolute")
    build(source, Path("../citysim.json"), work / "relative")
    assert json.loads((work / "relative/manifest.json").read_text()) == json.loads(
        (work / "absolute/manifest.json").read_text()
    )
    catalog = CitySimCatalog(work / "relative")
    mode = "joint" if projected else "local"
    assert catalog.windows(source.name, mode=mode) == [0]
    agents, targets, asset = catalog.load_window(source.name, 0, mode=mode, source=source)
    assert targets == (7,) and agents[7].trajectory.frames == list(range(0, 4000, 100))
    if projected:
        assert asset.parent.name == site.name
    else:
        assert asset is None


def test_catalog_keeps_named_site_symlink(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    site = tmp_path / "TestSite"
    try:
        site.symlink_to(data, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"Directory symlinks unavailable: {exc}")
    source, config = _write_catalog_inputs(data)
    output = tmp_path / "index"
    build(source, site / config.name, output)
    assert (output / "catalog/tracks/CitySim/TestSite/citysim.json").is_file()
    assert CitySimCatalog(output).windows(source.name, mode="local") == [0]


def test_build_local_catalog_grades_partial_neighbour(tmp_path):
    # The first window starts at 100 ms, so the 4000 ms sample still belongs to it.
    source, config = _write_catalog_inputs(tmp_path, range(3, 243))
    _append_sample(source, 8, 120, center_ft=(100, 200))
    _write_local_lanes(tmp_path, with_graph=True)
    output = tmp_path / "index"
    build(source, config, output)
    assert not list(output.rglob(source.name))
    catalog = CitySimCatalog(output)
    assert catalog.local_lanes(source.name)["unit"] == "m"
    assert catalog.windows(source.name, mode="local") == [4100]
    assert catalog.windows(source.name, mode="local", quality="AB") == [100, 4100]
    agents, targets, road = catalog.load_window(
        source.name, 100, mode="local", quality="AB", source=source
    )
    assert targets == (7,) and road is None
    assert agents[8].trajectory.frames == [4000]
    assert "local_out" in (output / "report/windows.csv").read_text()
    with pytest.raises(FileExistsError):
        build(source, config, output)


def test_build_projected_catalog_rejects_outside_neighbour(tmp_path, road):
    source, config = _write_catalog_inputs(tmp_path, road=road, speed=25)
    _append_sample(source, 8, 3, gps=(-81, 0.001))
    output = tmp_path / "index"
    build(source, config, output)
    catalog = CitySimCatalog(output)
    assert catalog.windows(source.name, quality="AB") == []
    assert catalog.windows(source.name, quality="all") == [0]
    assert "outside" in (output / "report/windows.csv").read_text()
    agents, ids, asset = catalog.load_window(source.name, 0, quality="all", source=source)
    assert ids == (7,) and set(agents) == {7, 8}
    assert asset.read_bytes() == road.read_bytes()


@pytest.mark.parametrize("car_id, reason", [(7, "Duplicate"), (7.5, "carId")])
def test_build_rejects_invalid_keys_off_grid(tmp_path, car_id, reason):
    source, config = _write_catalog_inputs(tmp_path)
    _append_sample(source, car_id, 1, speed_mph=0)
    with pytest.raises(ValueError, match=reason):
        build(source, config, tmp_path / "index")
    assert not (tmp_path / "index").exists()
