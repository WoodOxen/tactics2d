# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""CitySim source clocks, map calibration and preview regression tests."""

import csv
import json
import math
import re
from pathlib import Path

import polars as pl
import pytest

from tactics2d.dataset_parser import CitySimParser, TrajectoryParseResult
from tactics2d.scenario import Scenario, ScenarioBuilder
from tactics2d.traffic import ScenarioReplay

pytestmark = pytest.mark.dataset_parser


def recording(folder, frames, gps=None, *, speed=25):
    file = folder / "recording.csv"
    header = ["carId", "frameNum", "carCenterXft", "carCenterYft", "course", "speed"]
    header += [f"boundingBox{i}{axis}ft" for i in range(1, 5) for axis in "XY"]
    if gps is not None:
        header += ["carCenterLon", "carCenterLat"]
    with file.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        for i, frame in enumerate(frames):
            row = [7, frame, 10, 20, 90, speed, 0, 0, 10, 0, 10, 5, 0, 5]
            writer.writerow(row if gps is None else row + list(gps[i]))
    return file.name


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
    file = recording(tmp_path, [9, 3, 1, 4])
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
    file = recording(tmp_path, range(1, 7))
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
def test_citysim_filters_before_collecting_tracks(tmp_path, monkeypatch, ids):
    file = recording(tmp_path, range(10))
    with (tmp_path / file).open("a") as stream:
        stream.write("8,3,10,20,90,25,0,0,10,0,10,5,0,5\n")

    # Inspect the first materialized source rows, not just the final trajectory.
    collect = pl.LazyFrame.collect
    samples = []

    def capture(query, *args, **kwargs):
        data = collect(query, *args, **kwargs)
        if "carCenterXft" in data and not samples:
            samples.append((data["carId"].to_list(), data["frameNum"].to_list()))
        return data

    monkeypatch.setattr(pl.LazyFrame, "collect", capture)
    parser = CitySimParser(target_fps=10)
    result = parser.parse_trajectory(file, tmp_path, time_range=(100, 200), ids=ids)
    expected = ([7, 7], [3, 6]) if ids else ([], [])
    assert samples == [expected]
    assert list(result.participants) == [int(i) for i in ids]


@pytest.mark.parametrize(
    "frames,reason", [([1, 1], "Duplicate"), ([1.5], "frameNum"), ([-1], "frameNum")]
)
def test_invalid_samples(tmp_path, frames, reason):
    file = recording(tmp_path, frames)
    with pytest.raises(ValueError, match=reason):
        CitySimParser().parse_trajectory(file, tmp_path)


def test_no_samples_on_grid(tmp_path):
    file = recording(tmp_path, [1, 2])
    parser = CitySimParser(target_fps=10)
    result = parser.parse_trajectory(file, tmp_path)
    assert isinstance(result, TrajectoryParseResult)
    assert result.participants == {}
    assert result.time_range == parser.get_time_range(file, tmp_path) == (math.inf, -math.inf)


@pytest.mark.parametrize("guide", ["browser_frontend.md", "browser_frontend.zh.md"])
def test_preview_with_documented_downsampling_config(tmp_path, guide):
    from tactics2d.display.renderers.web.preview import load_dataset_preview_scene

    tutorial = Path(__file__).resolve().parents[1] / "docs" / "tutorial" / guide
    markdown = tutorial.read_text(encoding="utf-8")
    (example,) = re.findall(r'`(\{[^{}`]*"target_fps"[^{}`]*\})`', markdown)
    (tmp_path / "citysim.json").write_text(example, encoding="utf-8")
    file = recording(tmp_path, range(1, 10))

    scene = load_dataset_preview_scene("CitySim", tmp_path, file, frames=3)

    assert scene.frame_ids == [100, 200, 300]


def test_preview_rejects_empty_grid(tmp_path):
    from tactics2d.display.renderers.web.preview import load_dataset_preview_scene

    file = recording(tmp_path, [1, 2])
    (tmp_path / "citysim.json").write_text(json.dumps({"fps": 30, "target_fps": 10}))
    with pytest.raises(ValueError, match="No CitySim frames"):
        load_dataset_preview_scene("CitySim", tmp_path, file, frames=2)


@pytest.mark.parametrize("projected", [False, True])
def test_preview_start_collects_only_time_summary(tmp_path, road, monkeypatch, projected):
    from tactics2d.display.renderers.web.preview import load_dataset_preview_scene

    options = dict(fps=30, target_fps=10)
    gps = None
    if projected:
        options.update(xodr_file=road.name, course_axis_deg=90, skip_missing_gps=True)
        gps = [(-81, 0), (-1, -1), (-81, 91), (-81, 0), (-81, 0)]
    file = recording(tmp_path, [12, 0, 1, 6, 3], gps)
    (tmp_path / "citysim.json").write_text(json.dumps(options))
    collect = pl.LazyFrame.collect
    heights = []

    def capture(query, *args, **kwargs):
        data = collect(query, *args, **kwargs)
        heights.append(data.height)
        return data

    monkeypatch.setattr(pl.LazyFrame, "collect", capture)
    scene = load_dataset_preview_scene("CitySim", tmp_path, file, frames=1)
    assert scene.frame_ids == ([100] if projected else [0])
    assert heights[0] == 1


def test_time_range_validates_frames_and_projected_samples(tmp_path, road):
    options = dict(xodr_file=road, course_axis_deg=90, target_fps=10)
    parser = CitySimParser(**options, skip_missing_gps=True)
    file = recording(tmp_path, [0, 3], [(-1, -1), (-1, -1)])
    assert parser.get_time_range(file, tmp_path) == (math.inf, -math.inf)
    with pytest.raises(ValueError, match="2 missing GPS positions"):
        CitySimParser(**options).get_time_range(file, tmp_path)
    file = recording(tmp_path, [0, 3], [(-81, 0), (-81, 91)])
    with pytest.raises(ValueError, match="Invalid CitySim GPS"):
        parser.get_time_range(file, tmp_path)
    file = recording(tmp_path, [0, 1.5], [(-81, 0), (-1, -1)])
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
    file = recording(tmp_path, [0, 3, 6, 9], [(-1, -1), (-81, 0), (-1, -1), (-81, 0)])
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
    file = recording(tmp_path, [0], [(-81, 91)])
    with pytest.raises(ValueError, match="Invalid CitySim GPS"):
        parser.parse_trajectory(file, tmp_path)


@pytest.fixture
def late_gps_recording(tmp_path, road):
    gps = [(-1, -1)] * 2000 + [(-80.99999, -0.00001)] * 120
    source = tmp_path / recording(tmp_path, range(len(gps)), gps=gps, speed=0)
    config = tmp_path / "citysim.json"
    options = dict(
        fps=30, target_fps=10, xodr_file=road.name, course_axis_deg=90, skip_missing_gps=True
    )
    config.write_text(json.dumps(options))
    return source, config


def test_projection_after_integer_gps_sentinels(late_gps_recording):
    source, config = late_gps_recording
    parser = CitySimParser.from_config(config)
    assert parser.get_time_range(source.name, source.parent) == (66700, 70600)
    result = parser.parse_trajectory(source.name, source.parent)
    track = result.participants[7].trajectory
    assert track.frames == list(range(66700, 70700, 100))
    assert track.initial_state.location == pytest.approx((500001.113, -1.105), abs=0.001)


def test_catalog_after_integer_gps_sentinels(tmp_path, late_gps_recording):
    from tactics2d.dataset_parser import CitySimCatalog
    from tools.citysim.build_catalog import build, raw_issues

    source, config = late_gps_recording
    issues = list(raw_issues(source, CitySimParser.from_config(config)))
    assert issues == [(i * 1000 // 30, 7, "missing_gps") for i in range(2000)]
    output = tmp_path / "index"
    build(source, config, output)
    assert CitySimCatalog(output).windows(source.name) == [66700]


def test_projection_requires_metric_reference_and_gps(tmp_path, road):
    parser = CitySimParser(xodr_file=road, course_axis_deg=90)
    (tmp_path / "partial.csv").write_text("frameNum,carCenterLon\n1,-81\n")
    with pytest.raises(ValueError, match="carCenterLat"):
        parser.get_time_range("partial.csv", tmp_path)
    file = recording(tmp_path, [0])
    with pytest.raises(ValueError, match="carCenter"):
        parser.parse_trajectory(file, tmp_path)
    file = recording(tmp_path, [0], [(-81, 0)])
    road.write_text(road.read_text().replace("+units=m", "+units=ft"))
    with pytest.raises(ValueError, match="metric"):
        parser.parse_trajectory(file, tmp_path)


def test_preview_uses_sibling_clock_and_calibrated_map(tmp_path, road):
    orjson = pytest.importorskip("orjson")
    from tactics2d.display.renderers.web.preview import load_dataset_preview_scene

    file = recording(tmp_path, [3, 6, 9], [(-81, 0)] * 3)
    path = tmp_path / "citysim.json"
    options = dict(fps=30, target_fps=10, xodr_file=road.name, course_axis_deg=0)
    path.write_text(json.dumps(options))
    scene = load_dataset_preview_scene("CitySim", tmp_path, file, frames=2)
    assert scene.frame_ids == [100, 200]
    assert scene.map_.lanes
    assert scene.participants[7].get_state(100).heading == pytest.approx(-math.pi / 2)
    orjson.dumps(scene.sensor_for_frame(100))
    path.write_text(json.dumps(dict(options, xodr_file="../site.xodr")))
    with pytest.raises(ValueError, match="sibling"):
        CitySimParser.from_config(path)


@pytest.fixture
def local_catalog(tmp_path):
    import hashlib

    from tactics2d.dataset_parser import CitySimCatalog

    folder = tmp_path / "catalog/tracks/CitySim/Test"
    folder.mkdir(parents=True)
    (tmp_path / "report").mkdir()
    name = recording(folder, range(240))
    f = folder / name
    path = "tracks/CitySim/Test/" + name
    (folder / "citysim.json").write_text('{"fps":30,"target_fps":10}')
    (folder / "lane_graph.json").write_text(
        json.dumps(dict(site="Test", unit="m", axis="image X right, Y down", lanes=[]))
    )
    sha = hashlib.sha256(f.read_bytes()).hexdigest()
    (tmp_path / "report/recordings.csv").write_text(
        f"file,mode,site,sha256\n{name},track_only,Test,{sha}\n"
    )
    (tmp_path / "report/windows.csv").write_text(
        f"file,start_ms,grade\n{path},0,A\n{path},4000,C\n"
    )
    (tmp_path / "catalog/windows.jsonl").write_text(
        "".join(
            json.dumps(
                dict(file=path, start_ms=t, end_ms=t + 3900, target_track_ids=[7], projected=False)
            )
            + "\n"
            for t in (0, 4000)
        )
    )
    hashes = {
        p.relative_to(tmp_path).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in tmp_path.rglob("*")
        if p.is_file() and p != f
    }
    (tmp_path / "manifest.json").write_text(json.dumps(dict(version="5.0", sha256=hashes)))
    return CitySimCatalog(tmp_path), f


def test_catalog_gates_flagged_windows_and_preserves_clock(local_catalog):
    cat, f = local_catalog
    assert cat.windows(f.name, mode="local") == [0]
    assert cat.windows(f.name, mode="local", quality="AB") == [0]
    with pytest.raises(ValueError, match="Unavailable"):
        cat.windows(f.name)
    with pytest.raises(ValueError, match="No eligible"):
        cat.load_window(f.name, 4000, mode="local")
    agents, ids, road = cat.load_window(f.name, 4000, mode="local", quality="all")
    assert ids == (7,) and road is None
    assert agents[7].trajectory.frames == list(range(4000, 8000, 100))
    assert cat.local_lanes(f.name)["unit"] == "m"


def test_catalog_rejects_changed_source_or_graph(local_catalog):
    cat, f = local_catalog
    f.write_text("modified")
    with pytest.raises(ValueError, match="checksum"):
        cat.load_window(f.name, 0, mode="local")
    f.with_name("lane_graph.json").write_text("{}")
    with pytest.raises(ValueError, match="checksum"):
        cat.local_lanes(f.name)


def test_catalog_verifies_projected_map_before_parsing(tmp_path, road):
    import hashlib

    from tactics2d.dataset_parser import CitySimCatalog

    pytest.importorskip("pyproj")
    folder = tmp_path / "catalog/CitySim/Test"
    folder.mkdir(parents=True)
    (tmp_path / "report").mkdir()
    name = recording(folder, range(120), gps=[(-81, 0)] * 120)
    source = folder / name
    path = "CitySim/Test/" + name
    xodr = folder / road.name
    xodr.write_bytes(road.read_bytes())
    (folder / "citysim.json").write_text(
        json.dumps(dict(fps=30, target_fps=10, xodr_file=road.name, course_axis_deg=90))
    )
    sha = hashlib.sha256(source.read_bytes()).hexdigest()
    (tmp_path / "report/recordings.csv").write_text(
        f"file,mode,site,sha256\n{name},joint,Test,{sha}\n"
    )
    (tmp_path / "report/windows.csv").write_text(f"file,start_ms,grade\n{path},0,A\n")
    (tmp_path / "catalog/windows.jsonl").write_text(
        json.dumps(dict(file=path, start_ms=0, end_ms=3900, target_track_ids=[7], projected=True))
    )
    hashes = {
        p.relative_to(tmp_path).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in tmp_path.rglob("*")
        if p.is_file() and p != source
    }
    (tmp_path / "manifest.json").write_text(json.dumps(dict(version="4.0", sha256=hashes)))
    cat = CitySimCatalog(tmp_path)
    dest = source.rename(tmp_path / name)
    agents, ids, asset = cat.load_window(name, 0, source=dest)
    assert ids == (7,) and asset == xodr
    assert agents[7].trajectory.history_states[0].x == pytest.approx(500000, abs=1e-5)
    xodr.write_text("modified")
    with pytest.raises(ValueError, match="checksum"):
        cat.load_window(name, 0, source=dest)


@pytest.mark.parametrize("projected", [False, True])
def test_catalog_parent_relative_config_matches_absolute(tmp_path, monkeypatch, road, projected):
    from tactics2d.dataset_parser import CitySimCatalog
    from tools.citysim.build_catalog import build

    site = tmp_path / "TestSite"
    work = site / "work"
    work.mkdir(parents=True)
    config = site / "citysim.json"
    options = dict(fps=30, target_fps=10)
    gps = None
    if projected:
        road.rename(site / road.name)
        options.update(xodr_file=road.name, course_axis_deg=90, offset_m=[1, -2])
        gps = [(-81, 0)] * 120
    config.write_text(json.dumps(options))
    source = site / recording(site, range(120), gps=gps, speed=0)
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
    from tactics2d.dataset_parser import CitySimCatalog
    from tools.citysim.build_catalog import build

    data = tmp_path / "data"
    data.mkdir()
    site = tmp_path / "TestSite"
    try:
        site.symlink_to(data, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"Directory symlinks unavailable: {exc}")
    (data / "citysim.json").write_text('{"fps":30,"target_fps":10}')
    source = data / recording(data, range(120), speed=0)
    output = tmp_path / "index"
    build(source, site / "citysim.json", output)
    assert (output / "catalog/tracks/CitySim/TestSite/citysim.json").is_file()
    assert CitySimCatalog(output).windows(source.name, mode="local") == [0]


def test_build_local_catalog_grades_partial_neighbour(tmp_path):
    from tactics2d.dataset_parser import CitySimCatalog
    from tools.citysim.build_catalog import build

    source = tmp_path / recording(tmp_path, range(240), speed=0)
    with source.open("a") as f:
        f.write("8,126,100,200,90,25,0,0,10,0,10,5,0,5\n")
    config = tmp_path / "citysim.json"
    config.write_text('{"fps":30,"target_fps":10}')
    regions = tmp_path / "lane_regions.json"
    regions.write_text(
        json.dumps(
            dict(
                site=tmp_path.name,
                unit="m",
                axis="image X right, Y down",
                polygons=[dict(xy=[[0, 0], [10, 0], [10, 10], [0, 10]])],
            )
        )
    )
    output = tmp_path / "index"
    build(source, config, output)
    assert not list(output.rglob(source.name))
    catalog = CitySimCatalog(output)
    assert catalog.windows(source.name, mode="local") == [0]
    assert catalog.windows(source.name, mode="local", quality="AB") == [0, 4000]
    agents, targets, road = catalog.load_window(
        source.name, 4000, mode="local", quality="AB", source=source
    )
    assert targets == (7,) and road is None
    assert agents[8].trajectory.frames == [4200]
    assert "local_out" in (output / "report/windows.csv").read_text()
    with pytest.raises(FileExistsError):
        build(source, config, output)


def test_build_projected_catalog_rejects_outside_neighbour(tmp_path, road):
    from tactics2d.dataset_parser import CitySimCatalog
    from tools.citysim.build_catalog import build

    source = tmp_path / recording(tmp_path, range(120), [(-81, 0)] * 120)
    with source.open("a") as f:
        f.write("8,3,10,20,90,25,0,0,10,0,10,5,0,5,-81,0.001\n")
    config = tmp_path / "citysim.json"
    config.write_text(
        json.dumps(
            dict(fps=30, target_fps=10, xodr_file=road.name, course_axis_deg=90, offset_m=[1, -2])
        )
    )
    output = tmp_path / "index"
    build(source, config, output)
    cat = CitySimCatalog(output)
    assert cat.windows(source.name, quality="AB") == []
    assert cat.windows(source.name, quality="all") == [0]
    assert "outside" in (output / "report/windows.csv").read_text()
    agents, ids, asset = cat.load_window(source.name, 0, quality="all", source=source)
    assert ids == (7,) and set(agents) == {7, 8}
    assert asset.read_bytes() == road.read_bytes()


def test_build_catches_duplicates_off_grid(tmp_path):
    from tools.citysim.build_catalog import build

    config = tmp_path / "citysim.json"
    config.write_text('{"fps":30,"target_fps":10}')
    source = tmp_path / recording(tmp_path, [*range(120), 1])
    with pytest.raises(ValueError, match="Duplicate"):
        build(source, config, tmp_path / "index")
    assert not (tmp_path / "index").exists()


def test_map_recipe_refuses_unknown_input(tmp_path, road):
    from tools.citysim.repair_map import repair

    source = road.rename(tmp_path / "Intersection_A.xodr")
    original = source.read_bytes()
    with pytest.raises(ValueError, match="verified V4"):
        repair(source, tmp_path / "output")
    assert source.read_bytes() == original
    assert not (tmp_path / "output").exists()


def test_map_recipe_preserves_curve_endpoints_and_tangents():
    import xml.etree.ElementTree as ET

    import numpy as np

    from tools.citysim.repair_map import through, write_curve

    road = ET.fromstring('<road length="10"><planView/></road>')
    start, end = np.array([0.0, 0.0]), np.array([10.0, 2.0])
    tangent = np.array([1.0, 0.0])
    write_curve(road, through([start, end], tangent, tangent))
    segments = road.findall("planView/geometry")
    assert len(segments) > 1
    point = start
    direction = tangent
    for g in segments:
        assert [float(g.get(k)) for k in ("x", "y")] == pytest.approx(point, abs=1e-8)
        h = float(g.get("hdg"))
        u = np.array([np.cos(h), np.sin(h)])
        assert u == pytest.approx(direction, abs=1e-8)
        coefficients = np.array([[float(g[0].get(k + axis)) for axis in "UV"] for k in "abcd"])
        world = coefficients @ np.array([u, [-u[1], u[0]]])
        point = point + world.sum(axis=0)
        deriv = np.arange(4) @ world
        direction = deriv / np.linalg.norm(deriv)
    assert point == pytest.approx(end, abs=1e-8)
    assert direction == pytest.approx(tangent, abs=1e-8)


@pytest.mark.parametrize(
    "attributes, expected",
    [
        ({}, True),
        ({"allow": "all"}, True),
        ({"disallow": "all"}, False),
        ({"allow": "truck bus"}, False),
        ({"disallow": "passenger"}, False),
    ],
)
def test_sumo_passenger_access(attributes, expected):
    import xml.etree.ElementTree as ET

    from tools.citysim.check_sumo import allowed

    assert allowed(ET.Element("lane", attributes)) is expected
