# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for display module."""

import json
import logging
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import LineString, Point

import tactics2d.display.renderers as renderers
import tactics2d.display.renderers.web as web
from tactics2d import display
from tactics2d.display import (
    CameraMetadata,
    DisplayBackend,
    FrameCollector,
    FrameExporter,
    GifRecorder,
    NullBackend,
    ParticipantElement,
    PointCloudElement,
    RoadElement,
    SceneSnapshot,
    TrafficLightState,
    create_display_backend,
)
from tactics2d.display.backends.matplotlib import MatplotlibBackend
from tactics2d.display.backends.pygame import PygameBackend
from tactics2d.display.backends.web import BrowserBackend
from tactics2d.display.sensor import BEVCamera
from tactics2d.map.element import Lane, Map
from tactics2d.participant.element import Pedestrian, Vehicle
from tactics2d.participant.trajectory import State

pytestmark = pytest.mark.display


@pytest.mark.smoke
def test_display_exports_are_discoverable_and_cached():
    for package in (display, renderers, web):
        assert set(package.__all__) <= set(dir(package))
        for name in package.__all__:
            assert getattr(package, name) is vars(package)[name]
        with pytest.raises(AttributeError):
            getattr(package, "MissingRenderer")
    assert set(display.__all__).isdisjoint(renderers.__all__ + web.__all__)


@pytest.mark.parametrize(
    "statement,allowed",
    [
        ("assert isinstance(display.create_display_backend(None), display.NullBackend)", ()),
        (
            "assert display.SceneSnapshotConverter and display.FrameCollector",
            ("tactics2d.display.converter",),
        ),
        (
            "from tactics2d.display.backends.web import BrowserBackend\n"
            "from tactics2d.display.renderers.web import FrontendRenderer\n"
            "assert FrontendRenderer.iter_scenario_frames",
            ("web.renderer",),
        ),
        (
            "from tactics2d.display.renderers.web.preview import load_dataset_preview_scene",
            ("web.preview",),
        ),
        ("from tactics2d.display.backends.matplotlib import MatplotlibBackend", ("matplotlib",)),
        ("from tactics2d.display.backends.pygame import PygameBackend", ("pygame",)),
        ("from tactics2d.display.renderers.web import run_server", ("web.server", "fastapi")),
        (
            "from tactics2d import cli\nassert cli.parse_args(['status']).port == 8765",
            ("web.preview", "tactics2d.dataset_parser"),
        ),
        (
            "import tactics2d.dataset_parser as parsers\n"
            "assert 'WOMDParser' in dir(parsers)\n"
            "assert not hasattr(parsers, 'parse_womd')",
            ("tactics2d.dataset_parser",),
        ),
        ("from tactics2d.map.parser import NuScenesMapParser", ()),
    ],
)
def test_display_and_preview_load_only_requested_dependencies(statement, allowed):
    """Run each selection in a fresh interpreter, independent of collection order."""
    code = f"""
import sys
import tactics2d.display as display
assert set(display.__all__) <= set(dir(display))
assert not hasattr(display, "renderers")
assert "tactics2d.display.renderers" not in sys.modules
{statement}
modules = {{"matplotlib", "pygame", "fastapi", "tactics2d.dataset_parser",
           "tactics2d.display.converter",
           "tactics2d.dataset_parser.parse_levelx", "tactics2d.dataset_parser.parse_womd",
           "tactics2d.map.parser.parse_gis", "web.server", "web.preview", "web.renderer",
           "web.recording"}}
for name in modules.difference({allowed!r}):
    module = "tactics2d.display.renderers." + name if name.startswith("web.") else name
    assert module not in sys.modules, module
"""
    subprocess.run(
        [sys.executable, "-B", "-c", code],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
        timeout=60,
    )


# ---------------------------------------------------------------------------
# SceneSnapshot
# ---------------------------------------------------------------------------


class TestSceneSnapshot:
    def test_converter_uses_requested_pose_and_preserves_mixed_ids(self):
        map_ = Map()
        lane = Lane(7, LineString([(0, 2), (25, 2)]), LineString([(0, -2), (25, -2)]))
        map_.add_lane(lane)
        agents = {1: Vehicle(1, length=4, width=2), "1": Pedestrian("1")}
        for agent in agents.values():
            agent.add_state(State(100, x=10, y=1, heading=np.pi / 2, speed=2))
            agent.add_state(State(200, x=15, y=5, speed=3))
        converter = display.SceneSnapshotConverter()
        snapshot = converter.convert_from_simulator(agents, [1, "1"], map_, 100)
        snapshot.ego_participant_id = 1
        restored = SceneSnapshot.from_dict(snapshot.to_dict())
        assert restored.frame == restored.timestamp_ms == 100
        assert set(restored.participants) == set(restored.participant_ids_to_create) == {1, "1"}
        car = restored.participants[restored.ego_participant_id]
        assert car.position == (10, 1)
        assert car.velocity == pytest.approx((0, 2))
        assert car.rotation == pytest.approx(np.pi / 2)
        assert car.geometry == list(agents[1].geometry.coords)
        assert restored.road_elements[7].geometry == list(lane.geometry.coords)
        assert restored.participants["1"].radius == agents["1"].width / 2
        later = converter.convert_from_simulator(agents, ["1"], map_, 200)
        assert later.participant_ids_to_remove == [1]
        assert later.participants["1"].position == (15, 5)

    def test_camera_preserves_range_and_tracks_visible_bodies(self):
        camera = BEVCamera(1, Map(), (10, 15, 20, 25))
        ped = Pedestrian(2)
        ped.add_state(State(100, x=3, y=2))
        converter = display.SceneSnapshotConverter()

        def capture(ids):
            return converter.convert_from_camera(camera, {2: ped}, ids, 100, Point(3, 2), 0)

        first = capture([2])
        assert first.cameras[0].perception_range == camera.perception_range
        assert first.participant_ids_to_create == [2]
        assert not capture([2]).participant_ids_to_create
        assert capture([]).participant_ids_to_remove == [2]
        with closing(MatplotlibBackend()) as backend:
            backend.reset(first)
            assert backend._renderer.participants[2].radius == pytest.approx(ped.width / 2)
        web_body = BrowserBackend()._snapshot_to_sensors(first)[0]["participant_data"]
        assert web_body["participants"][0]["radius"] == pytest.approx(ped.width / 2)

    def test_incremental_snapshot_roundtrip(self):
        snapshot = SceneSnapshot(
            participant_ids_to_create=[1, 2],
            participant_ids_to_remove=[3],
            road_ids_to_remove=["old_road"],
        )
        restored = SceneSnapshot.from_dict(snapshot.to_dict())
        assert restored.version == "1.0" and restored.frame == 0
        assert not restored.road_elements and not restored.participants
        assert restored.participant_ids_to_create == [1, 2]
        assert restored.participant_ids_to_remove == [3]
        assert restored.road_ids_to_remove == ["old_road"]

    def test_full_snapshot_roundtrip(self):
        road = RoadElement(
            id_="lane_1", shape="polygon", geometry=[(0, 0), (1, 0), (1, 1), (0, 1)], type_="lane"
        )
        participant = ParticipantElement(
            id_=1,
            shape="polygon",
            geometry=[(0, 0), (1, 0), (1, 1), (0, 1)],
            position=(5, 5),
            rotation=0.0,
            type_="vehicle",
        )
        camera = CameraMetadata(id_="cam0", position=(0, 0), yaw=0.0, perception_range=50.0)
        light = TrafficLightState(id_="tl_1", position=(10, 10), state="green")
        pc = PointCloudElement(id_="pc1", points=[(1.0, 2.0), (3.0, 4.0)])

        snapshot = SceneSnapshot(
            version="1.0",
            frame=42,
            timestamp_ms=12345,
            scene_name="test_scene",
            road_elements={"lane_1": road},
            participants={1: participant},
            cameras=[camera],
            traffic_lights={"tl_1": light},
            point_clouds=[pc],
            ego_participant_id=1,
        )

        data = snapshot.to_dict()
        assert json.loads(snapshot.to_json()) == data
        assert data["frame"] == 42 and data["scene_name"] == "test_scene"
        assert snapshot.participants[1].type_ == "vehicle"

        restored = SceneSnapshot.from_dict(data)
        assert restored.frame == 42 and restored.ego_participant_id == 1
        assert set(restored.road_elements) == {"lane_1"}
        assert restored.road_elements["lane_1"].type_ == "lane"
        assert restored.participants[restored.ego_participant_id].id_ == 1
        assert restored.cameras[0].id_ == "cam0"
        assert restored.traffic_lights["tl_1"].state == "green"
        assert [cloud.id_ for cloud in restored.point_clouds] == ["pc1"]

    def test_from_dict_preserves_integer_road_keys(self):
        data = {
            "frame": 10,
            "road_elements": {
                1: {
                    "id_": 1,
                    "shape": "polygon",
                    "geometry": [[0.0, 0.0], [1.0, 0.0]],
                    "type_": "lane",
                }
            },
        }
        snapshot = SceneSnapshot.from_dict(data)
        assert snapshot.frame == 10
        assert 1 in snapshot.road_elements
        assert snapshot.road_elements[1].type_ == "lane"


# ---------------------------------------------------------------------------
# Backend factory
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mode, backend_type, name",
    [
        (None, NullBackend, "none"),
        ("none", NullBackend, "none"),
        ("browser", BrowserBackend, "browser"),
        ("matplotlib", MatplotlibBackend, "matplotlib"),
    ],
)
def test_create_display_backend(mode, backend_type, name):
    with closing(create_display_backend(mode)) as backend:
        assert isinstance(backend, backend_type)
        assert backend.backend_name == name


def test_unknown_render_mode_raises():
    with pytest.raises(ValueError, match="unknown_mode"):
        create_display_backend("unknown_mode")


# ---------------------------------------------------------------------------
# Recorder tests with a mock RGB backend
# ---------------------------------------------------------------------------


class _MockBackend(DisplayBackend):
    """Minimal backend that returns a dummy RGB array for recorder tests."""

    backend_name = "mock"
    supports_rgb_array = True
    is_headless = True

    def __init__(self):
        self.reset_count = 0
        self.close_count = 0

    def reset(self, snapshot=None):
        self.reset_count += 1

    def render(self, snapshot):
        return np.zeros((100, 100, 3), dtype=np.uint8)

    def close(self):
        self.close_count += 1


class TestFrameCollector:
    def test_null_backend_records_no_frames(self):
        backend = NullBackend()
        assert backend.is_headless
        assert not backend.supports_interactive
        assert not backend.supports_rgb_array
        with closing(FrameCollector(backend, "test_output")) as collector:
            collector.reset()
            assert collector.render(SceneSnapshot()) is None
            assert len(collector) == 0

    def test_collector_lifecycle(self):
        backend = _MockBackend()
        collector = FrameCollector(backend, "test_output")
        for _ in range(2):
            collector.render(SceneSnapshot())
        assert len(collector) == 2

        collector.reset()
        assert len(collector) == 0
        assert backend.reset_count == 1

        collector.close()
        assert backend.close_count == 1

    def test_save_not_implemented(self):
        collector = FrameCollector(_MockBackend(), "test_output")
        with pytest.raises(NotImplementedError):
            collector.save()


@pytest.mark.parametrize("writer", [GifRecorder, FrameExporter])
def test_empty_recording_warns_without_writing(writer, tmp_path, caplog):
    writer(_MockBackend(), tmp_path / "output").save()
    assert any(
        record.name == "tactics2d.display.recorder" and record.levelno == logging.WARNING
        for record in caplog.records
    )
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "writer, module, dependency",
    [(GifRecorder, "imageio", "imageio"), (FrameExporter, "PIL", "Pillow")],
)
def test_recorder_requires_encoder(writer, module, dependency, monkeypatch, tmp_path):
    recorder = writer(_MockBackend(), tmp_path / "output")
    recorder.render(SceneSnapshot())
    monkeypatch.setitem(sys.modules, module, None)
    with pytest.raises(ImportError, match=f"requires {dependency}"):
        recorder.save()


def test_save_gif(tmp_path):
    pytest.importorskip("imageio")
    path = tmp_path / "test.gif"
    recorder = GifRecorder(_MockBackend(), path)
    recorder.render(SceneSnapshot())
    recorder.save()
    assert path.read_bytes().startswith(b"GIF8")


def test_export_png_sequence(tmp_path):
    exporter = FrameExporter(_MockBackend(), tmp_path)
    for _ in range(3):
        exporter.render(SceneSnapshot())
    exporter.save()
    assert sorted(p.name for p in tmp_path.glob("*.png")) == [
        "frame_00000.png",
        "frame_00001.png",
        "frame_00002.png",
    ]


# ---------------------------------------------------------------------------
# MatplotlibBackend (headless, works in CI)
# ---------------------------------------------------------------------------


class TestMatplotlibBackend:
    def test_render_draws_an_emergency_lane_in_red(self):
        backend = MatplotlibBackend()
        assert backend.supports_rgb_array
        assert backend.is_headless
        backend.reset()

        lane = RoadElement(
            id_="lane",
            shape="polygon",
            type_="lane",
            color="emergency_lane",
            geometry=[(-10, -5), (10, -5), (10, 5), (-10, 5)],
        )
        snapshot = SceneSnapshot(
            frame=0,
            road_elements={lane.id_: lane},
            cameras=[CameraMetadata(id_="cam", position=(0, 0), yaw=0.0, perception_range=50.0)],
        )
        result = backend.render(snapshot)
        backend.close()

        assert isinstance(result, np.ndarray)
        assert result.ndim == 3
        assert result.shape[2] == 3  # RGB
        red, green, blue = result[result.shape[0] // 2, result.shape[1] // 2]
        assert red > max(green, blue)

    def test_render_across_resets(self):
        camera = CameraMetadata(id_="cam", position=(0, 0), yaw=0.0, perception_range=50.0)
        snapshot = SceneSnapshot(cameras=[camera])
        with closing(MatplotlibBackend()) as backend:
            assert backend.render(snapshot) is None
            for _ in range(3):
                backend.reset()
                assert isinstance(backend.render(snapshot), np.ndarray)


# ---------------------------------------------------------------------------
# PygameBackend
# ---------------------------------------------------------------------------


def test_pygame_renders_the_snapshot_without_an_id_zero(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    car = Vehicle("ego", length=4, width=2, color="red")
    car.add_state(State(100, x=40, y=30))
    snapshot = display.SceneSnapshotConverter().convert_from_simulator(
        {"ego": car}, ["ego"], Map(), 100, Point(40, 30)
    )
    with closing(PygameBackend(off_screen=True)) as backend:
        backend.reset(snapshot)
        image = backend.render(snapshot)
        red, green, blue = image[100, 100]
        assert red > max(green, blue)


@pytest.mark.parametrize("mode, off_screen", [("human", False), ("rgb_array", True)])
def test_pygame_render_modes(mode, off_screen, monkeypatch):
    # SDL's dummy driver lets CI exercise human mode without opening a window.
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    with closing(create_display_backend(mode)) as backend:
        assert isinstance(backend, PygameBackend)
        assert backend.backend_name == "pygame"
        assert backend._off_screen is off_screen
        backend.reset()
