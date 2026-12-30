# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Exercise SWIFTraj ingestion and map creation with synthetic observations."""

import json
import math
from fractions import Fraction
from zipfile import ZipFile

import numpy as np
import polars as pl
import pytest

from tactics2d.dataset_parser import SWIFTrajParser, TrajectoryParseResult
from tactics2d.participant.element import Cyclist, Vehicle
from tactics2d.scenario import ParticipantFilter, Scenario, ScenarioBuilder
from tools.swiftraj.build_map import _calibrate, build

pytestmark = pytest.mark.dataset_parser


@pytest.fixture
def recording(tmp_path):
    def make(
        frames,
        x,
        *,
        y=0.0,
        imputed=False,
        dt=0.1,
        config=None,
        vehicle_class="Truck",
        vehicle_id=7,
        suffix=".zip",
    ):
        data = pl.DataFrame(
            dict(
                frame_index=frames,
                ground_x=x,
                ground_y=y,
                is_imputed=imputed,
                lane_id=2,
                vehicle_id=vehicle_id,
                vehicle_class=vehicle_class,
                vehicle_length=6.0,
                vehicle_width=2.0,
            )
        ).with_columns(pixel_x=pl.col("ground_x") * 2 + 10, pixel_y=20 - pl.col("ground_y") * 2)
        path = tmp_path / ("test" + suffix)
        metadata = dict(
            data_file_name="test", frame_interval=dt, spatial_unit="m", start_timestamp_ms=999
        )
        path.with_suffix(".json").write_text(json.dumps(metadata))
        if suffix == ".csv":
            data.write_csv(path)
        else:
            data.group_by("vehicle_id", "vehicle_class", "vehicle_length", "vehicle_width").agg(
                pl.all()
            ).write_parquet(path.with_suffix(".parquet"))
        if suffix == ".zip":
            with ZipFile(path, "w") as archive:
                for ext in [".json", ".parquet"]:
                    archive.write(path.with_suffix(ext), "test/data/test" + ext)
                if config is not None:
                    archive.writestr("test/data/road_config_test.json", json.dumps(config))
        return path

    return make


@pytest.mark.parametrize("extension,fps", [(".csv", 6), (".parquet", 12), (".zip", 10)])
def test_formats_preserve_recording_clock_and_gaps(recording, extension, fps):
    indices = list(range(fps, -1, -1))
    path = recording(
        indices, indices, dt=1 / fps, imputed=[i == 3 for i in indices], suffix=extension
    )
    parser = SWIFTrajParser()
    assert parser.get_time_range(path) == (0, 1000)
    # Start on frame 1. Rounding relative to this window would shift later ticks.
    start = 1000 // fps
    result = parser.parse_trajectory(path.name, path.parent, (start, 1000), [7])
    assert isinstance(result, TrajectoryParseResult)
    assert result.time_range == (start, 1000)
    scene = ScenarioBuilder(result.participants).build(
        start_time_ms=start, duration_s=1, fps=fps, ego_id=7
    )
    expected = [i * 1000 // fps for i in range(1, fps + 1)]
    assert scene.frames == expected
    assert scene.ego.trajectory.frames == expected[:2] + expected[3:]
    assert scene.ego.get_state(start).vx == pytest.approx(fps)
    assert scene.ego.get_state(expected[3]).velocity is None
    assert scene.interpolated_frames == {}


def test_clock_with_noninteger_rate(recording):
    indices = range(1, 31)
    path = recording(indices, indices, dt=1001 / 30000, suffix=".csv")
    track = SWIFTrajParser().parse_trajectory(path).participants[7].trajectory
    expected = [i * 1001 // 30 for i in indices]
    assert track.frames == expected
    assert track.resample((33, 1034), Fraction(30000, 1001), max_gap_ms=0).frames == expected


def test_empty_selection_and_open_bounds(recording):
    path = recording([0, 1, 2], [0, 1, 2])
    parser = SWIFTrajParser()
    assert parser.parse_trajectory(path, time_range=(100, math.inf)).time_range == (100, 200)
    assert parser.parse_trajectory(path, time_range=(-math.inf, 100)).time_range == (0, 100)
    empty = (math.inf, -math.inf)
    assert parser.parse_trajectory(path, ids=[88]) == ({}, empty)
    assert parser.parse_trajectory(path, time_range=(201, math.inf)) == ({}, empty)
    imputed = recording([0], [1], imputed=[1], suffix=".csv")
    assert parser.get_time_range(imputed) == empty
    assert parser.parse_trajectory(imputed) == ({}, empty)


def test_measured_positions_and_optional_causal_filter(recording):
    path = recording(
        range(8),
        [0.0] * 8,
        y=[0.0, 1.0, 2.8, 3.0, 80.0, 11.0, 12.0, 12.0],
        imputed=[0, 0, 0, 0, 1, 0, 0, 0],
        suffix=".csv",
    )
    raw = SWIFTrajParser().parse_trajectory(path).participants[7]
    assert raw.get_state(0).velocity is None
    assert raw.get_state(200).y == 2.8
    assert raw.get_state(200).vy == pytest.approx(18)
    assert raw.get_state(700).speed == 0
    assert raw.get_state(700).heading == pytest.approx(math.pi / 2)

    parser = SWIFTrajParser(smooth=True)
    filtered = parser.parse_trajectory(path).participants[7]
    window = parser.parse_trajectory(path, time_range=(200, 200)).participants[7]
    assert filtered.get_state(200).y == window.get_state(200).y == pytest.approx(2.52)
    assert filtered.get_state(200).vy == pytest.approx(12)
    assert filtered.get_state(500).y == 11
    assert filtered.get_state(500).velocity is None
    assert filtered.get_state(500).heading == 0
    assert filtered.get_state(600).vy == pytest.approx(10)


def test_csv_mixed_numeric_columns_and_exact_ids(recording):
    path = recording([0], [0], suffix=".csv")
    id_ = 2**53
    path.write_text(
        "vehicle_id,vehicle_class,vehicle_length,vehicle_width,frame_index,ground_x,ground_y,is_imputed\n"
        + "".join(f"{id_},Bus,8,2,{i},0,0,0\n" for i in range(4100))
        + f"{id_+1},Car,4.7,1.9,4100,3.2,0.5,0\n"
    )
    parser = SWIFTrajParser()
    selected = parser.parse_trajectory(path, ids=[str(id_ + 1)]).participants
    assert list(selected) == [id_ + 1]
    assert selected[id_ + 1].length == 4.7
    assert selected[id_ + 1].get_state(410000).location == (3.2, 0.5)
    assert list(parser.parse_trajectory(path, ids=[float(id_)]).participants) == [id_]
    with pytest.raises(ValueError, match="integer"):
        parser.parse_trajectory(path, ids=[7.2])


def test_vehicle_categories_survive_selection_and_export(recording, tmp_path):
    path = recording(
        [0] * 5,
        range(5),
        vehicle_id=range(5),
        vehicle_class=["Bus", "Van", "Trailer", "Motorcycle", "Custom"],
    )
    actors = SWIFTrajParser().parse_trajectory(path).participants
    assert actors[4].type_ == "vehicle"
    scene = ScenarioBuilder(actors).build(
        start_time_ms=0,
        duration_s=0.1,
        fps=10,
        participant_filter=ParticipantFilter(types=["bus", "van", "trailer", "motorcycle"]),
    )
    target = tmp_path / "types.tactics"
    scene.save(target)
    restored = Scenario.load(target).participants
    assert {k: (type(p), p.type_, p.category) for k, p in restored.items()} == {
        0: (Vehicle, "bus", "Bus"),
        1: (Vehicle, "van", "Van"),
        2: (Vehicle, "trailer", "Trailer"),
        3: (Cyclist, "motorcycle", "Motorcycle"),
    }
    assert (restored[3].length, restored[3].width) == (6, 2)


def test_invalid_input(recording):
    parser = SWIFTrajParser()
    path = recording([0, 1, 2, 2], [0, 1, 2, 2], suffix=".csv")
    assert parser.parse_trajectory(path, time_range=(0, 100)).time_range == (0, 100)
    path = recording([1, 1], [0.0, 1.0], suffix=".parquet")
    with pytest.raises(ValueError, match="Duplicate"):
        parser.parse_trajectory(path)
    with pytest.raises(ValueError, match="Reversed"):
        parser.parse_trajectory(path, time_range=(10, 0))
    path = recording([1, 2], [1.0, float("nan")], suffix=".csv")
    with pytest.raises(ValueError, match="measurement"):
        parser.parse_trajectory(path)
    path = recording([1, 2], [0.0, 1.0], dt=0, suffix=".parquet")
    with pytest.raises(ValueError, match="interval"):
        parser.get_time_range(path)


def test_observed_cells_are_not_lanes(recording, tmp_path):
    source = recording([0, 1, 2], [-0.3, 1.8, 7.0], imputed=[0, 0, 1])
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


def _check_camera_layers(doc, path, style):
    from tactics2d.display.sensor import BEVCamera

    path.write_text(json.dumps(doc))
    result = SWIFTrajParser().parse_map(path)
    elements, ids = BEVCamera(1, result)._get_map_elements(set())
    assert len(ids) == len(doc["features"])
    assert {e["shape"] for e in elements["road_elements"]} == {"line", "polygon"}
    (line,) = (e for e in elements["road_elements"] if e["shape"] == "line")
    assert line["line_style"] == style
    assert {
        e.custom_tags["source_id"] for e in [*result.areas.values(), *result.roadlines.values()]
    } == {f["id"] for f in doc["features"]}
    return result


def test_annotations_and_explicit_exclusion(recording, tmp_path):
    config = {
        "shapes": [
            dict(label="laneline_1", shape_type="linestrip", points=[[10, 20], [14, 20]]),
            dict(
                label="workzone",
                shape_type="polygon",
                points=[[10, 20], [12, 18], [10, 18], [12, 20]],
            ),
            dict(label="laneline_2", shape_type="linestrip", points=[[1, 2]]),
            dict(label="laneline_3", shape_type="linestrip", points=[["oops", 0], [2, 3]]),
            dict(
                label="road", shape_type="polygon", points=[[10, 20], [26, 20], [26, 14], [10, 14]]
            ),
        ]
    }
    # The alternating subsample is collinear. Calibration needs all six observations.
    source = recording(range(6), [0, 0, 1, 1, 2, 2], y=[0, 1, 0, 1, 0, 1], config=config)
    with pytest.raises(ValueError, match=r"test shape 1 .*workzone"):
        build(source)
    doc = build(source, allow_partial=True)
    assert doc["max_error_m"] < 1e-10
    assert len(doc["features"]) == 2
    assert len(doc["excluded"]) == 3
    assert "test shape 2 (laneline_2)" in doc["excluded"][1]
    assert "test shape 3 (laneline_3)" in doc["excluded"][2]
    result = _check_camera_layers(doc, tmp_path / "lines.json", "solid")
    np.testing.assert_allclose(result.roadlines["1"].geometry.coords, [[0, 0], [2, 0]], atol=1e-10)
    source = recording(range(6), range(6), config=config)
    with pytest.raises(ValueError, match="Degenerate"):
        build(source)


def test_observed_traces_split_on_gaps(recording, tmp_path):
    path = recording([0, 1, 2, 3, 4, 8, 9, 10, 11, 12], [0, 2, 4, 6, 8, 30, 31, 32, 33, 34])
    doc = build(path)
    lines = [f for f in doc["features"] if f["label"] == "observed_trace_2"]
    assert len(lines) == 1
    assert lines[0]["geometry"]["coordinates"][-1] == (8.0, 0.0)
    _check_camera_layers(doc, tmp_path / "traces.json", "dashed")


def test_null_coordinates_break_history(recording):
    path = recording(range(4), [0.0, 1.0, None, 3.0], suffix=".csv")
    with pytest.warns(UserWarning, match="skipped 1"):
        people, _ = SWIFTrajParser().parse_trajectory(path)
    assert people[7].trajectory.frames == [0, 100, 300]
    assert people[7].trajectory.get_state(300).velocity is None


def test_invalid_map_and_bad_calibration(recording, tmp_path):
    source = recording(range(6), [0, 1, 2, 1, 0, 1], y=[0, 0, 0, 1, 1, 1], suffix=".csv")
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
    path = recording([0, 1], [1, 2], suffix=".parquet")
    with ZipFile(path.with_suffix(".zip"), "w") as z:
        z.write(path.with_suffix(".json"), "other.json")
        z.write(path.with_suffix(".parquet"), "other.parquet")
    doc = build(path.with_suffix(".zip"))
    assert doc["recording"] == "other"
    assert doc["declared_recording"] == "test"


def test_calibration_handles_narrow_full_rank_sample():
    # At 10 cm/pixel, a 3 mm error over the first sample's 1-pixel vertical span
    # extrapolates to 30 cm at y=100.
    pixels = np.array([[0, 0], [0, 100], [10, 1], [10, 100], [20, 0], [20, 100]])
    ground_m = pixels * [0.1, -0.1]
    ground_m[2, 1] += 0.003
    columns = ["pixel_x", "pixel_y", "ground_x", "ground_y"]
    matrix, error_m = _calibrate(pl.DataFrame(np.column_stack([pixels, ground_m]), schema=columns))

    projected_m = pixels @ matrix[:2] + matrix[2]
    residuals_m = np.linalg.norm(projected_m - ground_m, axis=1)
    assert error_m == pytest.approx(residuals_m.max())
    assert error_m <= 0.003 + 1e-12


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
    path.write_text(json.dumps(build(source)))
    result = SWIFTrajParser().parse_map(path)
    data, _ = BEVCamera(1, result)._get_map_elements(set())
    renderer = PygameRenderer((64, 64), 8, (4, 4, 4, 4))
    renderer.render({})
    background = renderer.get_observation()
    renderer.render({"map_data": data})
    assert np.any(renderer.get_observation() != background)


def test_vehicle_and_map_layers_remain_visible(recording, tmp_path):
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
        for label, r in [("workzone_2", 6), ("lane_23", 10), ("road_1", 14)]
    ]
    shapes.append(dict(label="laneline_1", shape_type="linestrip", points=[[0, 20], [20, 20]]))
    source = recording(
        range(6),
        [0, 1, 2, 1, 0, 1],
        y=[0, 0, 0, 1, 1, 1],
        config={"shapes": shapes},
        vehicle_class="Bus",
    )
    map_path = tmp_path / "annotated.json"
    map_path.write_text(json.dumps(build(source)))
    parser = SWIFTrajParser()
    participants, _ = parser.parse_trajectory(source)
    assert participants[7].type_ == "bus"
    result = parser.parse_map(map_path)
    assert {a.custom_tags["swiftraj"] for a in result.areas.values()} == {
        "road_1",
        "lane_23",
        "workzone_2",
    }
    data, _, _ = BEVCamera(1, result).update(
        0, participants, [7], position=Point(0, 0), heading=np.pi / 2
    )
    renderer = MatplotlibRenderer((160, 160), (-8, 8), (-8, 8), dpi=100, auto_scale=False)
    try:
        renderer.update(data)
        (marking,) = renderer.road_lines.values()
        assert renderer.participants[7].get_zorder() > marking[0].get_zorder()
        renderer.fig.canvas.draw()
        mpl = np.asarray(renderer.fig.canvas.buffer_rgba())[:, :, :3]
        pygame = PygameRenderer((160, 160), 10, (8, 8, 8, 8))
        pygame.render(data)
        for pixels in (mpl, pygame.get_observation()):
            for color in ("black", "dark-gray", "yellow", "light-turquoise"):
                rgb = tuple(bytes.fromhex(COLOR_PALETTE[color][1:]))
                assert np.any(np.all(pixels == rgb, axis=-1)), color
    finally:
        plt.close(renderer.fig)
