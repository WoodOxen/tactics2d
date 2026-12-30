# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Exercise SWIFTraj ingestion and map creation with synthetic observations."""

import json
import math
from zipfile import ZipFile

import numpy as np
import polars as pl
import pytest

from tactics2d.dataset_parser import SWIFTrajParser, TrajectoryParseResult
from tactics2d.scenario import Scenario, ScenarioBuilder
from tools.swiftraj.build_map import build

pytestmark = pytest.mark.dataset_parser


@pytest.fixture
def recording(tmp_path):
    def make(frames, x, *, y=None, imputed=None, dt=0.1, config=None, vehicle_class="Truck"):
        n = len(frames)
        if y is None:
            y = [0.0] * n
        columns = dict(
            frame_index=frames,
            lane_id=[2] * n,
            ground_x=x,
            ground_y=y,
            is_imputed=imputed if imputed is not None else [False] * n,
            pixel_x=np.asarray(x) * 2 + 10,
            pixel_y=20 - np.asarray(y) * 2,
        )
        df = pl.DataFrame(columns).with_columns(
            vehicle_id=pl.lit(7),
            vehicle_class=pl.lit(vehicle_class),
            vehicle_length=pl.lit(6.0),
            vehicle_width=pl.lit(2.0),
        )
        path = tmp_path / "test"
        df.write_csv(path.with_suffix(".csv"))
        df.group_by("vehicle_id", "vehicle_class", "vehicle_length", "vehicle_width").agg(
            [pl.col(c) for c in columns]
        ).write_parquet(path.with_suffix(".parquet"))
        path.with_suffix(".json").write_text(
            json.dumps(
                dict(
                    data_file_name="test",
                    frame_interval=dt,
                    spatial_unit="m",
                    start_timestamp_ms=999,
                )
            )
        )
        with ZipFile(path.with_suffix(".zip"), "w") as archive:
            for ext in [".json", ".parquet"]:
                archive.write(path.with_suffix(ext), "test/data/test" + ext)
            if config is not None:
                archive.writestr("test/data/road_config_test.json", json.dumps(config))
        return path

    return make


@pytest.mark.parametrize("extension", [".csv", ".parquet", ".zip"])
@pytest.mark.parametrize("fps", [6, 10, 12])
def test_formats_and_timestamps(recording, extension, fps):
    path = recording([fps, 1, 0], [float(fps), 1.0, 0.0], dt=1 / fps).with_suffix(extension)
    parser = SWIFTrajParser()
    assert parser.get_time_range(path) == (0, 1000)
    end = round(1000 / fps)
    result = parser.parse_trajectory(path.name, path.parent, (0, end), [7])
    assert isinstance(result, TrajectoryParseResult)
    participants, bounds = result
    assert bounds == (0, end)
    assert participants[7].length == 6
    assert participants[7].width == 2
    track = participants[7].trajectory
    assert track.frames == [0, end]
    assert track.get_state(end).vx == pytest.approx(fps)
    assert parser.parse_trajectory(path, ids=[88]) == ({}, (math.inf, -math.inf))
    after, after_bounds = parser.parse_trajectory(path, time_range=(end, math.inf))
    assert after_bounds == (end, 1000)
    assert after[7].trajectory.frames == [end, 1000]
    before, before_bounds = parser.parse_trajectory(path, time_range=(-math.inf, end))
    assert before_bounds == (0, end)
    assert before[7].trajectory.frames == [0, end]
    full, full_bounds = parser.parse_trajectory(path, time_range=(-math.inf, math.inf))
    assert full_bounds == (0, 1000)
    assert full[7].trajectory.frames == [0, end, 1000]
    assert parser.parse_trajectory(path, time_range=(math.inf, math.inf)) == (
        {},
        (math.inf, -math.inf),
    )
    empty = recording([0, 1], [0.0, 1.0], imputed=[1, 1], dt=1 / fps).with_suffix(extension)
    assert parser.get_time_range(empty) == (math.inf, -math.inf)
    assert parser.parse_trajectory(empty) == ({}, (math.inf, -math.inf))


def test_scenario_export_preserves_recording_clock_and_gaps(recording, tmp_path):
    source = recording(range(5), [0.0, 1.0, 2.0, 3.0, 4.0], imputed=[0, 0, 1, 0, 0]).with_suffix(
        ".zip"
    )
    result = SWIFTrajParser().parse_trajectory(source, time_range=(100, 400))
    builder = ScenarioBuilder(result.participants, time_range=result.time_range)
    scene = builder.build(start_time_ms=100, duration_s=0.4, fps=10, ego_id=7)
    path = tmp_path / "window.tactics"
    scene.save(path)
    restored = Scenario.load(path)

    assert restored.time_range == (100, 500)
    assert restored.ego.trajectory.frames == [100, 300, 400]
    assert restored.ego.get_state(100).vx == pytest.approx(10)
    assert restored.ego.get_state(300).vx == 0
    assert restored.interpolated_frames == {}


def test_causal_filter_and_gaps(recording):
    path = recording(
        range(7), [0.0, 1.0, 2.8, 3.0, 80.0, 11.0, 12.0], imputed=[0, 0, 0, 0, 1, 0, 0]
    ).with_suffix(".csv")
    filtered = SWIFTrajParser()
    track = filtered.parse_trajectory(path)[0][7].trajectory
    raw = SWIFTrajParser(smooth=False).parse_trajectory(path)[0][7].trajectory
    assert raw.get_state(200).x == 2.8
    assert 2 < track.get_state(200).x < 2.8
    window = filtered.parse_trajectory(path, time_range=(200, 200))[0][7].trajectory
    assert window.frames == [200]
    assert window.get_state(200).x == track.get_state(200).x
    assert 400 not in track.frames
    assert track.get_state(500).x == 11
    assert track.get_state(500).vx == 0
    assert track.get_state(600).vx == pytest.approx(10)


def test_invalid_input(recording):
    parser = SWIFTrajParser()
    path = recording([1, 1], [0.0, 1.0]).with_suffix(".parquet")
    with pytest.raises(ValueError, match="Duplicate"):
        parser.parse_trajectory(path)
    with pytest.raises(ValueError, match="Reversed"):
        parser.parse_trajectory(path, time_range=(10, 0))
    path = recording([1, 2], [1.0, float("nan")]).with_suffix(".csv")
    with pytest.raises(ValueError, match="measurement"):
        parser.parse_trajectory(path)
    path = recording([1, 2], [0.0, 1.0], dt=0).with_suffix(".parquet")
    with pytest.raises(ValueError, match="interval"):
        parser.get_time_range(path)


def test_observed_cells_are_not_lanes(recording, tmp_path):
    source = recording([0, 1, 2], [-0.3, 1.8, 7.0], imputed=[0, 0, 1]).with_suffix(".zip")
    doc = build(source)
    assert doc["layer"] == "observed_coverage"
    path = tmp_path / "map.json"
    path.write_text(json.dumps(doc))
    parser = SWIFTrajParser()
    result = parser.parse_map(path, recording="test")
    assert not result.lanes
    assert sum(a.geometry.area for a in result.areas.values()) == 8
    with pytest.raises(ValueError, match="Wrong recording"):
        parser.parse_map(path, recording="other")


def test_annotations_and_explicit_exclusion(recording, tmp_path):
    config = {
        "shapes": [
            dict(label="laneline_1", shape_type="linestrip", points=[[10, 20], [14, 20]]),
            dict(
                label="workzone",
                shape_type="polygon",
                points=[[10, 20], [12, 18], [10, 18], [12, 20]],
            ),
        ]
    }
    source = recording(
        range(6), [0, 1, 2, 1, 0, 1], y=[0, 0, 0, 1, 1, 1], config=config
    ).with_suffix(".zip")
    with pytest.raises(ValueError, match="workzone"):
        build(source)
    doc = build(source, allow_partial=True)
    assert len(doc["excluded"]) == 1
    path = tmp_path / "lines.json"
    path.write_text(json.dumps(doc))
    result = SWIFTrajParser().parse_map(path)
    np.testing.assert_allclose(result.roadlines["1"].geometry.coords, [[0, 0], [2, 0]], atol=1e-10)
    source = recording(range(6), range(6), config=config).with_suffix(".zip")
    with pytest.raises(ValueError, match="Degenerate"):
        build(source)


def test_observed_traces_split_on_gaps(recording):
    path = recording(
        [0, 1, 2, 3, 4, 8, 9, 10, 11, 12], [0, 2, 4, 6, 8, 30, 31, 32, 33, 34]
    ).with_suffix(".zip")
    doc = build(path)
    lines = [f for f in doc["features"] if f["label"] == "observed_trace_2"]
    assert len(lines) == 1
    assert lines[0]["geometry"]["coordinates"][-1] == (8.0, 0.0)


def test_null_coordinates_break_history(recording):
    path = recording(range(4), [0.0, 1.0, 2.0, 3.0]).with_suffix(".csv")
    df = pl.read_csv(path)
    df.with_columns(
        pl.when(pl.col("frame_index") != 2).then(pl.col("ground_x")).alias("ground_x")
    ).write_csv(path)
    with pytest.warns(UserWarning, match="skipped 1"):
        people, _ = SWIFTrajParser().parse_trajectory(path)
    assert people[7].trajectory.frames == [0, 100, 300]
    assert people[7].trajectory.get_state(300).vx == 0


def test_invalid_map_and_bad_calibration(recording, tmp_path):
    from tools.swiftraj.build_map import _calibrate

    source = recording(range(6), [0, 1, 2, 1, 0, 1], y=[0, 0, 0, 1, 1, 1]).with_suffix(".csv")
    df = pl.read_csv(source).with_columns(
        (pl.col("pixel_x") + (pl.col("frame_index") == 3).cast(pl.Int64)).alias("pixel_x")
    )
    with pytest.raises(ValueError, match="residual"):
        _calibrate(df)
    doc = build(source)
    doc["features"].append(doc["features"][0])
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="Duplicate"):
        SWIFTrajParser().parse_map(path)


def test_recording_identity_uses_actual_member(recording):
    path = recording([0, 1], [1, 2])
    with ZipFile(path.with_suffix(".zip"), "w") as z:
        z.write(path.with_suffix(".json"), "other.json")
        z.write(path.with_suffix(".parquet"), "other.parquet")
    doc = build(path.with_suffix(".zip"))
    assert doc["recording"] == "other"
    assert doc["declared_recording"] == "test"


@pytest.mark.parametrize("annotated", [False, True])
def test_camera_draws_map_features(recording, tmp_path, annotated):
    from tactics2d.display.sensor import BEVCamera

    shapes = [
        dict(label="road", shape_type="polygon", points=[[10, 20], [26, 20], [26, 14], [10, 14]]),
        dict(label="laneline_1", shape_type="linestrip", points=[[10, 20], [26, 20]]),
    ]
    source = recording(
        range(6),
        [0, 2, 4, 6, 8, 10],
        y=[0, 0, 1, 1, 0, 0],
        config={"shapes": shapes} if annotated else None,
    ).with_suffix(".zip")
    doc = build(source)
    path = tmp_path / "reference.json"
    path.write_text(json.dumps(doc))
    result = SWIFTrajParser().parse_map(path)
    elements, ids = BEVCamera(1, result)._get_map_elements(set())
    assert len(ids) == len(doc["features"])
    assert {e["shape"] for e in elements["road_elements"]} == {"line", "polygon"}
    (line,) = (e for e in elements["road_elements"] if e["shape"] == "line")
    assert line["line_style"] == ("solid" if annotated else "dashed")
    assert {
        e.custom_tags["source_id"] for e in [*result.areas.values(), *result.roadlines.values()]
    } == {f["id"] for f in doc["features"]}


@pytest.mark.parametrize("points", [[[1, 2]], [[1, 2], [None]], [["oops", 0], [2, 3]]])
def test_bad_shape_construction_has_context(recording, points):
    shapes = [
        dict(label="laneline_1", shape_type="linestrip", points=[[10, 20], [14, 20]]),
        dict(label="laneline_2", shape_type="linestrip", points=points),
    ]
    source = recording(
        range(6), [0, 1, 2, 1, 0, 1], y=[0, 0, 0, 1, 1, 1], config={"shapes": shapes}
    ).with_suffix(".zip")
    with pytest.raises(ValueError, match="test shape 1 .*laneline_2"):
        build(source)
    doc = build(source, allow_partial=True)
    assert len(doc["features"]) == 1
    assert len(doc["excluded"]) == 1
    assert "test shape 1 (laneline_2)" in doc["excluded"][0]


def test_retry_calibration_with_collinear_subsample(recording):
    config = {
        "shapes": [dict(label="laneline_1", shape_type="linestrip", points=[[10, 20], [14, 20]])]
    }
    source = recording(
        range(6), [0, 0, 1, 1, 2, 2], y=[0, 1, 0, 1, 0, 1], config=config
    ).with_suffix(".zip")
    assert build(source)["max_error_m"] < 1e-10


@pytest.mark.parametrize("line_only", [False, True])
def test_reference_layer_contrasts_with_pygame_background(recording, tmp_path, line_only):
    pytest.importorskip("pygame")
    from tactics2d.display.renderers.pygame.renderer import PygameRenderer
    from tactics2d.display.sensor import BEVCamera

    config = None
    if line_only:
        config = {
            "shapes": [
                dict(label="laneline_1", shape_type="linestrip", points=[[10, 20], [14, 20]])
            ]
        }
    source = recording(range(6), [0, 0, 1, 1, 2, 2], y=[0, 1, 0, 1, 0, 1], config=config)
    path = tmp_path / "layer.json"
    path.write_text(json.dumps(build(source.with_suffix(".zip"))))
    result = SWIFTrajParser().parse_map(path)
    data, _ = BEVCamera(1, result)._get_map_elements(set())
    renderer = PygameRenderer((64, 64), 8, (4, 4, 4, 4))
    renderer.render({})
    background = renderer.get_observation()
    renderer.render({"map_data": data})
    assert np.any(renderer.get_observation() != background)


@pytest.mark.parametrize("reverse", [False, True])
def test_road_fill_does_not_hide_lane_or_workzone(recording, tmp_path, reverse):
    pytest.importorskip("pygame")
    from matplotlib import pyplot as plt
    from shapely.geometry import Point

    from tactics2d.display.renderers.config import COLOR_PALETTE
    from tactics2d.display.renderers.matplotlib.renderer import MatplotlibRenderer
    from tactics2d.display.renderers.pygame.renderer import PygameRenderer
    from tactics2d.display.sensor import BEVCamera

    shapes = [
        dict(
            label=label,
            shape_type="polygon",
            points=[[10 - r, 20 - r], [10 + r, 20 - r], [10 + r, 20 + r], [10 - r, 20 + r]],
        )
        for label, r in [("road", 12), ("lane_23", 8), ("workzone", 4)]
    ]
    if reverse:
        shapes.reverse()
    source = recording(
        range(6), [0, 1, 2, 1, 0, 1], y=[0, 0, 0, 1, 1, 1], config={"shapes": shapes}
    )
    path = tmp_path / "overlap.json"
    path.write_text(json.dumps(build(source.with_suffix(".zip"))))
    result = SWIFTrajParser().parse_map(path)
    assert {a.custom_tags["swiftraj"] for a in result.areas.values()} == {
        "road",
        "workzone",
        "lane_23",
    }
    data, _, _ = BEVCamera(1, result).update(0, {}, [], position=Point(0, 0), heading=np.pi / 2)
    renderer = MatplotlibRenderer((160, 160), (-8, 8), (-8, 8), dpi=100, auto_scale=False)
    try:
        renderer.update(data)
        renderer.fig.canvas.draw()
        mpl = np.asarray(renderer.fig.canvas.buffer_rgba())[:, :, :3]
        pygame = PygameRenderer((160, 160), 10, (8, 8, 8, 8))
        pygame.render(data)
        for pixels in (mpl, pygame.get_observation()):
            for color in ("black", "dark-gray", "yellow"):
                rgb = tuple(bytes.fromhex(COLOR_PALETTE[color][1:]))
                assert np.any(np.all(pixels == rgb, axis=-1)), color
    finally:
        plt.close(renderer.fig)


@pytest.mark.parametrize(
    "vehicle_class,expected_type",
    [("Truck", "truck"), ("Car", "car"), ("Bus", "vehicle"), ("CustomClass", "vehicle")],
)
def test_participants_render_above_annotated_map(recording, tmp_path, vehicle_class, expected_type):
    pytest.importorskip("pygame")
    from matplotlib import pyplot as plt
    from shapely.geometry import Point

    from tactics2d.display.renderers.config import COLOR_PALETTE
    from tactics2d.display.renderers.matplotlib.renderer import MatplotlibRenderer
    from tactics2d.display.renderers.pygame.renderer import PygameRenderer
    from tactics2d.display.sensor import BEVCamera

    shapes = [
        dict(
            label=label,
            shape_type="polygon",
            points=[[10 - r, 20 - r], [10 + r, 20 - r], [10 + r, 20 + r], [10 - r, 20 + r]],
        )
        for label, r in [("road", 14), ("lane_23", 10), ("workzone", 6)]
    ]
    source = recording(
        range(6),
        [0, 1, 2, 1, 0, 1],
        y=[0, 0, 0, 1, 1, 1],
        config={"shapes": shapes},
        vehicle_class=vehicle_class,
    ).with_suffix(".zip")
    map_path = tmp_path / "annotated.json"
    map_path.write_text(json.dumps(build(source)))
    parser = SWIFTrajParser()
    participants, _ = parser.parse_trajectory(source)
    assert participants[7].type_ == expected_type
    result = parser.parse_map(map_path)
    data, _, _ = BEVCamera(1, result).update(
        0, participants, [7], position=Point(0, 0), heading=np.pi / 2
    )
    renderer = MatplotlibRenderer((160, 160), (-8, 8), (-8, 8), dpi=100, auto_scale=False)
    try:
        renderer.update(data)
        renderer.fig.canvas.draw()
        mpl = np.asarray(renderer.fig.canvas.buffer_rgba())[:, :, :3]
        pygame = PygameRenderer((160, 160), 10, (8, 8, 8, 8))
        pygame.render(data)
        body_rgb = tuple(bytes.fromhex(COLOR_PALETTE["light-turquoise"][1:]))
        for pixels in (mpl, pygame.get_observation()):
            assert np.any(np.all(pixels == body_rgb, axis=-1))
    finally:
        plt.close(renderer.fig)
