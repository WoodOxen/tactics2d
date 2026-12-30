# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for display module."""

import json
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest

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
    def test_minimal_creation(self):
        snapshot = SceneSnapshot()
        assert snapshot.version == "1.0"
        assert snapshot.frame == 0
        assert len(snapshot.road_elements) == 0
        assert len(snapshot.participants) == 0

    def test_full_snapshot_round_trip(self):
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
        # JSON object keys are strings. The participant ID itself stays numeric.
        assert restored.participants["1"].id_ == 1
        assert restored.cameras[0].id_ == "cam0"
        assert restored.traffic_lights["tl_1"].state == "green"
        assert [cloud.id_ for cloud in restored.point_clouds] == ["pc1"]

    def test_incremental_fields(self):
        snapshot = SceneSnapshot(
            participant_ids_to_create=[1, 2],
            participant_ids_to_remove=[3],
            road_ids_to_remove=["old_road"],
        )
        restored = SceneSnapshot.from_dict(snapshot.to_dict())
        assert restored.participant_ids_to_create == [1, 2]
        assert restored.participant_ids_to_remove == [3]
        assert restored.road_ids_to_remove == ["old_road"]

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
# Backend ABC and NullBackend
# ---------------------------------------------------------------------------


class TestDisplayBackend:
    def test_abc_cannot_instantiate(self):
        with pytest.raises(TypeError):
            DisplayBackend()  # abstract methods not implemented


class TestNullBackend:
    def test_lifecycle(self):
        backend = NullBackend()
        assert not backend.supports_interactive
        assert not backend.supports_rgb_array
        assert backend.is_headless

        backend.reset()
        result = backend.render(SceneSnapshot())
        assert result is None
        backend.close()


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
    def test_non_array_not_recorded(self):
        # NullBackend returns None. Rendering without pixels must leave the buffer empty.
        collector = FrameCollector(NullBackend(), "test_output")
        assert collector.render(SceneSnapshot()) is None
        assert len(collector) == 0

    def test_collect_and_reset(self):
        backend = _MockBackend()
        collector = FrameCollector(backend, "test_output")
        for _ in range(2):
            collector.render(SceneSnapshot())
        assert len(collector) == 2

        collector.reset()
        assert len(collector) == 0
        assert backend.reset_count == 1

    def test_save_not_implemented(self):
        collector = FrameCollector(_MockBackend(), "test_output")
        with pytest.raises(NotImplementedError):
            collector.save()

    def test_close_closes_backend(self):
        backend = _MockBackend()
        collector = FrameCollector(backend, "test_output")

        collector.close()
        assert backend.close_count == 1


@pytest.mark.parametrize("writer", [GifRecorder, FrameExporter])
def test_empty_recording_warns_without_writing(writer, tmp_path, caplog):
    writer(_MockBackend(), tmp_path / "output").save()
    assert "No frames" in caplog.text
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

    def test_render_before_reset_returns_none(self):
        backend = MatplotlibBackend()
        result = backend.render(SceneSnapshot())
        assert result is None
        backend.close()

    def test_multiple_reset_cycles(self):
        backend = MatplotlibBackend()
        for _ in range(3):
            backend.reset()
            result = backend.render(
                SceneSnapshot(
                    frame=0,
                    cameras=[
                        CameraMetadata(id_="cam", position=(0, 0), yaw=0.0, perception_range=50.0)
                    ],
                )
            )
            assert isinstance(result, np.ndarray)
        backend.close()


# ---------------------------------------------------------------------------
# PygameBackend (mode selection and lifecycle only)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode, off_screen", [("human", False), ("rgb_array", True)])
def test_pygame_render_modes(mode, off_screen, monkeypatch):
    # SDL's dummy driver lets CI exercise human mode without opening a window.
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    with closing(create_display_backend(mode)) as backend:
        assert isinstance(backend, PygameBackend)
        assert backend.backend_name == "pygame"
        assert backend._off_screen is off_screen
        backend.reset()
