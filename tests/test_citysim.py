# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""CitySim source clocks, map calibration and preview regression tests."""

import csv
import json
import math

import pytest

from tactics2d.dataset_parser import CitySimParser

pytestmark = pytest.mark.dataset_parser


def recording(folder, frames, gps=None):
    file = folder / "recording.csv"
    header = ["carId", "frameNum", "carCenterXft", "carCenterYft", "course", "speed"]
    header += [f"boundingBox{i}{axis}ft" for i in range(1, 5) for axis in "XY"]
    if gps is not None:
        header += ["carCenterLon", "carCenterLat"]
    with file.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        for i, frame in enumerate(frames):
            row = [7, frame, 10, 20, 90, 25, 0, 0, 10, 0, 10, 5, 0, 5]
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
    assert parser.parse_trajectory(file, tmp_path, (101, 102)) == ({}, (None, None))
    assert parser.parse_trajectory(file, tmp_path, ids=[]) == ({}, (None, None))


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
    with pytest.raises(ValueError, match="No CitySim frames"):
        parser.get_time_range(file, tmp_path)
    assert parser.parse_trajectory(file, tmp_path) == ({}, (None, None))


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


def test_projection_requires_metric_reference_and_gps(tmp_path, road):
    parser = CitySimParser(xodr_file=road, course_axis_deg=90)
    file = recording(tmp_path, [0])
    with pytest.raises(ValueError, match="carCenter"):
        parser.parse_trajectory(file, tmp_path)
    file = recording(tmp_path, [0], [(-81, 0)])
    road.write_text(road.read_text().replace("+units=m", "+units=ft"))
    with pytest.raises(ValueError, match="metric"):
        parser.parse_trajectory(file, tmp_path)


def test_preview_uses_sibling_clock_and_calibrated_map(tmp_path, road):
    orjson = pytest.importorskip("orjson")
    from tactics2d.display.renderers.web.preview import load_citysim_preview_scene

    file = recording(tmp_path, [3, 6, 9], [(-81, 0)] * 3)
    path = tmp_path / "citysim.json"
    options = dict(fps=30, target_fps=10, xodr_file=road.name, course_axis_deg=0)
    path.write_text(json.dumps(options))
    scene = load_citysim_preview_scene(tmp_path, file, frames=2)
    assert scene.frame_ids == [100, 200]
    assert scene.map_.lanes
    assert scene.participants[7].get_state(100).heading == pytest.approx(-math.pi / 2)
    orjson.dumps(scene.sensor_for_frame(100))
    path.write_text(json.dumps(dict(options, xodr_file="../site.xodr")))
    with pytest.raises(ValueError, match="sibling"):
        CitySimParser.from_config(path)
