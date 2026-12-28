# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Frontend server smoke tests."""

import asyncio
import json
import re
import signal
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from urllib import error as url_error

import pytest

# tactics2d internal module imports (lifted from test function bodies)
import tactics2d.cli as cli_module
import tactics2d.dataset_parser as dataset_parser
import tactics2d.display.renderers.web as frontend
import tactics2d.display.renderers.web.preview as preview
import tactics2d.display.renderers.web.renderer as renderer_module
import tactics2d.display.renderers.web.server as server_module
import tactics2d.display.sensor as sensor_module
import tactics2d.map.parser as map_parser


def test_frontend_app_health_endpoint():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    client = TestClient(server_module.create_app())
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "running"

    with client.websocket_connect("/ws") as websocket:
        assert websocket.receive_json() == {"type": "client.count", "clients": 1}
        websocket.send_json({"type": "render.ack", "frame_id": 3})

    assert client.get("/health").json()["last_ack"] == 3


def test_frontend_frame_drop_when_browser_is_busy():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    client = TestClient(server_module.create_app())
    with client.websocket_connect("/ws") as websocket:
        assert websocket.receive_json()["type"] == "client.count"

        response = client.post("/api/frame", json={"frame": 10, "sensors": []})
        assert response.json()["status"] == "ok"
        assert response.json()["delivered"] == 1
        assert client.get("/health").json()["render_busy"] is True

        response = client.post(
            "/api/frame", json={"frame": 11, "sensors": [], "drop_if_busy": True}
        )
        assert response.json()["status"] == "dropped"
        assert response.json()["dropped_frames"] == 1

        assert websocket.receive_json()["frame_id"] == 10
        websocket.send_json({"type": "render.ack", "frame_id": 10})

    health = client.get("/health").json()
    assert health["last_ack"] == 10
    assert health["render_busy"] is False


def test_concurrent_streams_ack_by_sequence_and_merge_snapshots():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    def stream_frame(sensor_id, frame):
        return {
            "frame": frame,
            "sensors": [{"id": sensor_id, "perception_range": 50, "position": [0, 0]}],
            "remove_missing_sensors": False,
        }

    client = TestClient(server_module.create_app())
    with client.websocket_connect("/ws") as websocket:
        assert websocket.receive_json()["type"] == "client.count"

        # Two environments both number their frames from zero.
        client.post("/api/frame", json=stream_frame("env-a", 0))
        client.post("/api/frame", json=stream_frame("env-b", 0))
        message_a = websocket.receive_json()
        message_b = websocket.receive_json()
        assert message_a["frame_id"] == message_b["frame_id"] == 0
        assert message_a["seq"] != message_b["seq"]

        # Acking env-a's frame must not clear env-b's in-flight frame.
        websocket.send_json({"type": "render.ack", "frame_id": 0, "seq": message_a["seq"]})
        response = client.post(
            "/api/frame", json={**stream_frame("env-a", 1), "drop_if_busy": True}
        )
        assert response.json()["status"] == "dropped"

        websocket.send_json({"type": "render.ack", "frame_id": 0, "seq": message_b["seq"]})
        for _ in range(100):
            if not client.get("/health").json()["render_busy"]:
                break
        assert client.get("/health").json()["render_busy"] is False

    # A new browser receives the merged snapshot with both environments.
    with client.websocket_connect("/ws") as websocket:
        assert websocket.receive_json()["type"] == "client.count"
        snapshot = websocket.receive_json()

    sensor_ids = {sensor["id"] for sensor in snapshot["payload"]["sensors"]}
    assert sensor_ids == {"env-a", "env-b"}


def test_frontend_replays_latest_frame_to_new_browser():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    client = TestClient(server_module.create_app())
    response = client.post("/api/frame", json={"frame": 15, "sensors": []})
    assert response.json()["delivered"] == 0

    with client.websocket_connect("/ws") as websocket:
        assert websocket.receive_json()["type"] == "client.count"
        cached_frame = websocket.receive_json()

    assert cached_frame["type"] == "frame.update"
    assert cached_frame["frame_id"] == 15


def test_frontend_replays_snapshot_to_new_browser():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    first_frame = {
        "frame": 1,
        "sensors": [
            {
                "id": "camera-1",
                "perception_range": 50,
                "position": [0, 0],
                "map_data": {
                    "road_id_to_remove": [],
                    "road_elements": [
                        {
                            "id": 10,
                            "shape": "line",
                            "geometry": [[0, 0], [1, 1]],
                            "color": "roadline",
                            "type": "roadline",
                        }
                    ],
                },
                "participant_data": {
                    "participant_id_to_create": [1],
                    "participant_id_to_remove": [],
                    "participants": [{"id": 1, "shape": "circle", "position": [0, 0]}],
                },
            }
        ],
    }
    next_frame = {
        "frame": 2,
        "sensors": [
            {
                "id": "camera-1",
                "perception_range": 50,
                "position": [1, 0],
                "map_data": {"road_id_to_remove": [], "road_elements": []},
                "participant_data": {
                    "participant_id_to_create": [],
                    "participant_id_to_remove": [],
                    "participants": [{"id": 1, "shape": "circle", "position": [1, 0]}],
                },
            }
        ],
    }

    client = TestClient(server_module.create_app())
    client.post("/api/frame", json=first_frame)
    client.post("/api/frame", json=next_frame)

    with client.websocket_connect("/ws") as websocket:
        assert websocket.receive_json()["type"] == "client.count"
        cached_frame = websocket.receive_json()

    sensor = cached_frame["payload"]["sensors"][0]
    assert cached_frame["frame_id"] == 2
    assert sensor["map_data"]["road_elements"][0]["id"] == 10
    assert sensor["participant_data"]["participants"][0]["position"] == [1, 0]


def test_preview_options_endpoint_derives_defaults_from_discovery(monkeypatch, tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    folder = tmp_path / "rounD" / "data"
    folder.mkdir(parents=True)
    (folder / "00_tracks.csv").touch()
    monkeypatch.setenv(preview.DATA_ROOT_ENV, str(tmp_path))

    client = TestClient(server_module.create_app())
    response = client.get("/api/preview/options")

    assert response.status_code == 200
    payload = response.json()
    assert "highD" in payload["levelx_datasets"]
    assert str(tmp_path.resolve()) in payload["data_roots"]
    assert payload["defaults"]["dataset"] == "rounD"
    assert payload["defaults"]["folder"] == str(folder)
    assert payload["defaults"]["file"] == "0"


def test_get_data_roots_reads_environment(monkeypatch, tmp_path):
    root = tmp_path / "roots"
    root.mkdir()
    monkeypatch.setenv(preview.DATA_ROOT_ENV, str(root))

    assert preview.get_data_roots()[0] == root.resolve()


def test_get_data_roots_skips_missing_directories(monkeypatch, tmp_path):
    monkeypatch.setenv(preview.DATA_ROOT_ENV, str(tmp_path / "missing"))

    assert (tmp_path / "missing").resolve() not in preview.get_data_roots()


def test_discover_levelx_datasets_finds_official_layout(monkeypatch, tmp_path):
    folder = tmp_path / "highD" / "data"
    folder.mkdir(parents=True)
    (folder / "07_tracks.csv").touch()
    (folder / "12_tracks.csv").touch()
    (folder / "12_tracksMeta.csv").touch()
    (folder / "notes.txt").touch()
    monkeypatch.setenv(preview.DATA_ROOT_ENV, str(tmp_path))

    discovered = preview.discover_levelx_datasets()

    entry = next(item for item in discovered if item["dataset"] == "highD")
    assert entry["folder"] == str(folder)
    assert entry["files"] == [7, 12]


def test_discover_levelx_datasets_supports_flat_layout(monkeypatch, tmp_path):
    folder = tmp_path / "uniD"
    folder.mkdir(parents=True)
    (folder / "03_tracks.csv").touch()
    monkeypatch.setenv(preview.DATA_ROOT_ENV, str(tmp_path))

    discovered = preview.discover_levelx_datasets()

    entry = next(item for item in discovered if item["dataset"] == "uniD")
    assert entry["folder"] == str(folder)
    assert entry["files"] == [3]


def test_record_endpoints_write_jsonl(monkeypatch, tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    monkeypatch.setenv("TACTICS2D_RECORD_DIR", str(tmp_path))
    client = TestClient(server_module.create_app())

    response = client.post("/api/record/start", json={"name": "test-rec"})
    assert response.status_code == 200
    assert response.json()["status"] == "recording"

    client.post("/api/frame", json={"frame": 1, "sensors": []})
    client.post("/api/frame", json={"frame": 2, "sensors": []})

    response = client.post("/api/record/stop")
    assert response.status_code == 200
    assert response.json()["status"] == "saved"
    assert response.json()["frames"] == 2

    recording_file = tmp_path / "test-rec.jsonl"
    assert recording_file.is_file()
    lines = [line for line in recording_file.read_text().splitlines() if line.strip()]
    assert len(lines) == 2
    assert json.loads(lines[0])["frame_id"] == 1

    response = client.get("/api/recordings")
    assert any(item["name"] == "test-rec" for item in response.json()["recordings"])


def test_record_start_twice_returns_conflict(monkeypatch, tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    monkeypatch.setenv("TACTICS2D_RECORD_DIR", str(tmp_path))
    client = TestClient(server_module.create_app())

    assert client.post("/api/record/start", json={"name": "first"}).status_code == 200
    response = client.post("/api/record/start", json={"name": "second"})
    assert response.status_code == 409
    assert response.json()["name"] == "first"


def test_record_export_transcodes_to_mp4(tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    ffmpeg = server_module._find_ffmpeg()
    if ffmpeg is None:
        pytest.skip("ffmpeg is not available")

    source = tmp_path / "input.mp4"
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=0.4:size=64x64:rate=10",
            str(source),
        ],
        check=True,
    )

    client = TestClient(server_module.create_app())
    response = client.post(
        "/api/record/export", content=source.read_bytes(), headers={"Content-Type": "video/mp4"}
    )

    assert response.status_code == 200
    assert response.headers["content-type"] == "video/mp4"
    assert response.content[4:8] == b"ftyp"


def test_publish_frame_serializes_numpy_payload(tmp_path):
    """Parser-built payloads (e.g. inD pedestrians) may carry numpy scalars."""
    np = pytest.importorskip("numpy")

    manager = server_module.ConnectionManager()
    manager.start_recording(tmp_path / "numpy.jsonl")
    payload = {
        "frame": np.int64(1600),
        "sensors": [
            {
                "id": "cam",
                "position": [np.float64(1.5), np.float64(-2.5)],
                "participant_data": {"participants": [{"id": 9, "position": np.array([1.0, 2.0])}]},
            }
        ],
    }
    asyncio.run(manager.publish_frame(payload, frame_id=np.int64(1600)))
    manager.stop_recording()

    lines = [json.loads(line) for line in (tmp_path / "numpy.jsonl").read_text().splitlines()]
    sensor = lines[-1]["payload"]["sensors"][0]
    assert lines[-1]["frame_id"] == 1600
    assert sensor["position"] == [1.5, -2.5]
    assert sensor["participant_data"]["participants"][0]["position"] == [1.0, 2.0]


def test_record_export_pads_to_aligned_dimensions(tmp_path):
    """Widths that are not a multiple of 4 crash buggy hardware H.264 decoders."""
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    ffmpeg = server_module._find_ffmpeg()
    if ffmpeg is None:
        pytest.skip("ffmpeg is not available")

    source = tmp_path / "input.mp4"
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=0.4:size=62x30:rate=10",
            str(source),
        ],
        check=True,
    )

    client = TestClient(server_module.create_app())
    response = client.post(
        "/api/record/export", content=source.read_bytes(), headers={"Content-Type": "video/mp4"}
    )
    assert response.status_code == 200

    output = tmp_path / "output.mp4"
    output.write_bytes(response.content)
    probe = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", str(output)], capture_output=True, text=True
    )
    match = re.search(r" (\d{2,5})x(\d{2,5})[ ,]", probe.stderr)
    assert match is not None, probe.stderr
    width, height = int(match.group(1)), int(match.group(2))
    assert width % 4 == 0 and height % 4 == 0
    assert (width, height) == (64, 32)


def test_record_export_rejects_invalid_video():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    if server_module._find_ffmpeg() is None:
        pytest.skip("ffmpeg is not available")

    client = TestClient(server_module.create_app())
    response = client.post(
        "/api/record/export", content=b"not a video", headers={"Content-Type": "video/mp4"}
    )

    assert response.status_code == 400


def test_replay_endpoint_requires_name(monkeypatch, tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    monkeypatch.setenv("TACTICS2D_RECORD_DIR", str(tmp_path))
    client = TestClient(server_module.create_app())

    response = client.post("/api/preview/replay", json={})
    assert response.status_code == 400


def test_replay_task_streams_recording(monkeypatch, tmp_path):
    monkeypatch.setenv("TACTICS2D_RECORD_DIR", str(tmp_path))
    recording_file = tmp_path / "clip.jsonl"
    frames = [
        {"frame_id": index, "time": 0.0, "payload": {"frame": index, "sensors": []}}
        for index in range(3)
    ]
    recording_file.write_text("\n".join(json.dumps(frame) for frame in frames) + "\n")

    manager = server_module.ConnectionManager()
    status = {}

    # On Python <= 3.9 asyncio primitives bind to a loop at construction, so
    # the Event must be created inside the coroutine run by asyncio.run.
    async def run_replay():
        pause_event = asyncio.Event()
        pause_event.set()
        await server_module._run_recording_replay(
            manager, status, {"name": "clip", "max_fps": 100}, pause_event
        )

    asyncio.run(run_replay())

    assert status["status"] == "complete"
    assert status["total_frames"] == 3
    assert status["sent_frames"] == 3


@pytest.fixture(params=["replay", "dataset"])
def playback(request, monkeypatch):
    stamps = [15, 80]
    if request.param == "replay":
        records = [{"frame_id": stamp, "payload": {"frame": stamp}} for stamp in stamps]
        monkeypatch.setattr(server_module, "_load_recording", lambda path: records)
        return server_module._run_recording_replay, {"name": "trip"}

    async def load_scene(payload):
        return SimpleNamespace(
            sensor_id="camera",
            actual_time_range=(15, 80),
            iter_frames=lambda: stamps,
            sensor_for_frame=lambda stamp: {"id": "camera", "frame": stamp},
        )

    monkeypatch.setattr(server_module, "_load_preview_scene", load_scene)
    return server_module._run_dataset_preview, {"dataset": "test"}


def test_playback_pause_loop_and_cancel(playback):
    run, payload = playback

    async def exercise():
        status, frames = {}, []
        blocked = asyncio.Event()

        class PauseEvent(asyncio.Event):
            async def wait(self):
                if not self.is_set():
                    blocked.set()
                return await super().wait()

        gate = PauseEvent()
        gate.set()

        async def publish(data, **options):
            frames.append((data, options, status.copy()))
            if len(frames) in (1, 3):
                gate.clear()
            if len(frames) == 2:
                return {"status": "dropped", "dropped_frames": 4}
            return {"status": "ok"}

        manager = SimpleNamespace(publish_frame=publish)
        task = asyncio.create_task(
            run(manager, status, dict(payload, loop=True, max_fps=200), gate)
        )
        await asyncio.wait_for(blocked.wait(), timeout=2)
        assert status["status"] == "paused" and status["paused"]
        assert status["progress"] == 0.5 and status["sent_frames"] == 1
        assert len(frames) == 1
        blocked.clear()
        gate.set()
        await asyncio.wait_for(blocked.wait(), timeout=2)
        assert [options["frame_id"] for _, options, _ in frames] == [15, 80, 15]
        assert frames[-1][2]["progress"] == 1
        assert status["frame_index"] == 1 and status["loop_count"] == 1
        assert status["sent_frames"] == 2 and status["dropped_frames"] == 4
        first, options, initial = frames[0]
        assert options == dict(frame_id=15, wait_ack=True, ack_timeout=0.01, drop_if_busy=True)
        if "name" in payload:
            assert first == {"frame": 15}
            assert initial["recording"] == "trip" and initial["message"] == "replaying"
        else:
            assert first["sensors"] == [{"id": "camera", "frame": 15}]
            assert first["layout"] == "grid" and first["remove_missing_sensors"]
            assert initial["actual_time_range"] == (15, 80)
        task.cancel()
        await task
        assert status["status"] == "stopped" and not status["paused"]

    asyncio.run(exercise())


def test_playback_invalid_fps_reports_error(playback):
    run, payload = playback
    status = {}

    async def exercise():
        await run(None, status, dict(payload, max_fps="invalid"), asyncio.Event())

    asyncio.run(exercise())
    assert status["status"] == "error" and "invalid" in status["message"]


def test_empty_dataset_finishes_even_when_looping(monkeypatch):
    async def load(payload):
        return SimpleNamespace(sensor_id="empty", actual_time_range=(0, 0), iter_frames=lambda: [])

    async def exercise():
        status = {}
        await server_module._run_dataset_preview(None, status, {"loop": True}, asyncio.Event())
        assert status["status"] == "complete" and status["total_frames"] == 0
        assert status["progress"] == 1 and status["sent_frames"] == 0

    monkeypatch.setattr(server_module, "_load_preview_scene", load)
    asyncio.run(exercise())


def test_playback_subtracts_processing_time_from_frame_interval(playback, monkeypatch):
    run, payload = playback
    delays = []
    now = 0.0

    async def publish(data, **options):
        nonlocal now
        now += 0.25 if options["frame_id"] == 15 else 1.5
        return {"status": "ok"}

    async def sleep(delay):
        delays.append(delay)

    async def exercise():
        gate = asyncio.Event()
        gate.set()
        with monkeypatch.context() as patch:
            patch.setattr(asyncio.get_running_loop(), "time", lambda: now)
            patch.setattr(asyncio, "sleep", sleep)
            await run(SimpleNamespace(publish_frame=publish), {}, dict(payload, max_fps=0), gate)

    asyncio.run(exercise())
    # Zero FPS is clamped to 1. A late frame still yields to pause and stop requests.
    assert delays == [0.75, 0.0]


def test_dataset_pause_during_sensor_preparation(monkeypatch):
    async def exercise():
        gate = asyncio.Event()
        gate.set()
        status, frames = {}, []

        async def prepare(func, frame):
            gate.clear()
            return func(frame)

        async def load(payload):
            return SimpleNamespace(
                sensor_id="sensor",
                actual_time_range=(0, 0),
                iter_frames=lambda: [0],
                sensor_for_frame=lambda frame: {"id": "sensor"},
            )

        async def publish(data, **options):
            frames.append(data)
            return {"status": "ok"}

        monkeypatch.setattr(server_module, "_load_preview_scene", load)
        monkeypatch.setattr(server_module, "_to_thread", prepare)
        task = asyncio.create_task(
            server_module._run_dataset_preview(
                SimpleNamespace(publish_frame=publish), status, {}, gate
            )
        )
        await asyncio.sleep(0)
        assert not frames and status["status"] == "paused"
        gate.set()
        await asyncio.wait_for(task, timeout=2)
        assert len(frames) == 1 and status["status"] == "complete"

    asyncio.run(exercise())


def test_discover_maps_includes_scanned_osm_files(monkeypatch, tmp_path):
    osm = tmp_path / "custom" / "my_map.osm"
    osm.parent.mkdir(parents=True)
    osm.touch()
    monkeypatch.setenv(preview.DATA_ROOT_ENV, str(tmp_path))

    maps = preview.discover_maps()

    entry = next(item for item in maps if item["osm_path"] == str(osm.resolve()))
    assert entry["dataset"] is None
    assert entry["name"] == "custom/my_map.osm"


def test_preview_map_endpoint_publishes_frame():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    client = TestClient(server_module.create_app())
    response = client.post(
        "/api/preview/map", json={"osm_path": "tests/cases/OsmSamples/cross.osm", "lanelet2": True}
    )

    assert response.status_code == 200
    assert response.json()["status"] == "complete"
    assert client.get("/health").json()["last_frame_id"] == 0


def test_preview_pause_and_resume_endpoints():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    client = TestClient(server_module.create_app())

    response = client.post("/api/preview/pause", json={})
    assert response.status_code == 200
    assert response.json()["status"] == "paused"
    assert response.json()["paused"] is True

    response = client.post("/api/preview/resume", json={})
    assert response.status_code == 200
    assert response.json()["status"] == "running"
    assert response.json()["paused"] is False


def test_live_preview_endpoint_sets_live_status():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    client = TestClient(server_module.create_app())
    response = client.post("/api/preview/live", json={})

    assert response.status_code == 200
    assert response.json()["status"] == "running"
    assert response.json()["source"] == "live"
    assert client.get("/api/preview/status").json()["source"] == "live"


def test_live_preview_endpoint_preserves_existing_live_snapshot():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    frame = {
        "frame": 7,
        "sensors": [
            {
                "id": "camera-1",
                "map_data": {
                    "road_id_to_remove": [],
                    "road_elements": [
                        {
                            "id": 10,
                            "shape": "line",
                            "geometry": [[0, 0], [1, 1]],
                            "color": "roadline",
                            "type": "roadline",
                        }
                    ],
                },
                "participant_data": {
                    "participant_id_to_create": [],
                    "participant_id_to_remove": [],
                    "participants": [],
                },
            }
        ],
    }

    client = TestClient(server_module.create_app())
    client.post("/api/frame", json=frame)
    response = client.post("/api/preview/live", json={})

    assert response.json()["sensor_count"] == 1
    assert response.json()["frame"] == 7

    with client.websocket_connect("/ws") as websocket:
        assert websocket.receive_json()["type"] == "client.count"
        cached_frame = websocket.receive_json()

    sensor = cached_frame["payload"]["sensors"][0]
    assert sensor["map_data"]["road_elements"][0]["id"] == 10


def test_frame_endpoint_marks_programmatic_stream_as_live():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    client = TestClient(server_module.create_app())
    response = client.post("/api/frame", json={"frame": 42, "sensors": [{"id": "camera"}]})

    assert response.status_code == 200
    status = client.get("/api/preview/status").json()
    assert status["status"] == "running"
    assert status["source"] == "live"
    assert status["frame"] == 42
    assert status["sensor_count"] == 1


def test_paused_live_preview_drops_programmatic_frames():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    client = TestClient(server_module.create_app())
    client.post("/api/preview/live", json={})
    client.post("/api/preview/pause", json={})
    response = client.post("/api/frame", json={"frame": 43, "sensors": [{"id": "camera"}]})

    assert response.status_code == 200
    assert response.json()["status"] == "paused"
    assert client.get("/api/preview/status").json()["paused"] is True


def test_demo_frame_contains_sensor_payloads():
    frame = server_module._demo_frame(0)

    assert frame["frame"] == 0
    assert len(frame["sensors"]) == 2
    assert frame["sensors"][0]["map_data"]["road_elements"]
    assert frame["sensors"][0]["viewport_aspect"] == 16 / 9


def test_frontend_programmatic_entrypoints_are_exported():

    assert frontend.FrontendRenderer
    assert frontend.FrontendServer
    assert frontend.ensure_frontend_server
    assert frontend.start_server_process
    assert frontend.stop_server_process


def test_cli_preview_map_arguments():

    args = cli_module.parse_args(
        [
            "preview",
            "map",
            "tests/cases/OsmSamples/cross.osm",
            "--map-config",
            "highD_1",
            "--no-open",
        ]
    )

    assert args.command == "preview"
    assert args.preview_command == "map"
    assert args.map_config == "highD_1"
    assert args.open_browser is False


def test_cli_preview_dataset_arguments():

    args = cli_module.parse_args(
        [
            "preview",
            "dataset",
            "--dataset",
            "highD",
            "--folder",
            "data/highD",
            "--file",
            "11",
            "--no-open",
            "--frames",
            "10",
            "--loop",
        ]
    )

    assert args.command == "preview"
    assert args.preview_command == "dataset"
    assert args.dataset == "highD"
    assert args.folder == Path("data/highD")
    assert args.file == "11"
    assert args.open_browser is False
    assert args.frames == 10
    assert args.loop is True


def test_cli_command_handlers_call_frontend(monkeypatch, capsys, tmp_path):
    calls = []

    class FakeRenderer:
        def __init__(self, host="127.0.0.1", port=8765, max_fps=60):
            self.host = host
            self.port = port
            self.max_fps = max_fps
            self.base_url = f"http://{host}:{port}"

        def wait_until_ready(self, timeout):
            calls.append(("wait", self.host, self.port, timeout))
            return True

        def health(self):
            return {"status": "running", "port": self.port}

        def preview_demo(self, **kwargs):
            calls.append(("preview_demo", kwargs))

        def preview_map(self, *args, **kwargs):
            calls.append(("preview_map", args, kwargs))

        def preview_dataset(self, **kwargs):
            calls.append(("preview_dataset", kwargs))

    monkeypatch.setattr(frontend, "FrontendRenderer", FakeRenderer)
    monkeypatch.setattr(
        renderer_module,
        "start_server_process",
        lambda *args: calls.append(("start_process", args)) or SimpleNamespace(pid=42),
    )
    monkeypatch.setattr(frontend, "run_server", lambda *args: calls.append(("run_server", args)))
    monkeypatch.setattr(
        renderer_module,
        "stop_server_process",
        lambda pid_file: calls.append(("stop", pid_file)) or 42,
    )
    monkeypatch.setattr(
        preview,
        "ensure_frontend_server",
        lambda host, port, max_fps, open_browser: calls.append(
            ("ensure", host, port, max_fps, open_browser)
        )
        or FakeRenderer(host, port, max_fps),
    )

    cli_module._start(
        SimpleNamespace(
            background=True,
            host="127.0.0.1",
            port=8765,
            demo=True,
            max_fps=30,
            open_browser=False,
            pid_file=tmp_path / "frontend.pid",
        )
    )
    cli_module._start(
        SimpleNamespace(
            background=False,
            host="0.0.0.0",
            port=9000,
            demo=False,
            max_fps=60,
            open_browser=True,
            pid_file=None,
        )
    )
    cli_module._stop(SimpleNamespace(pid_file=tmp_path / "frontend.pid"))
    cli_module._status(SimpleNamespace(host="127.0.0.1", port=8765))
    assert json.loads(capsys.readouterr().out)["status"] == "running"

    cli_module._preview(
        SimpleNamespace(
            preview_command="demo", host="127.0.0.1", port=8765, max_fps=30, open_browser=False
        )
    )
    cli_module._preview(
        SimpleNamespace(
            preview_command="map",
            host="127.0.0.1",
            port=8765,
            max_fps=30,
            open_browser=False,
            osm=Path("map.osm"),
            lanelet2=False,
            map_config="plain",
        )
    )
    cli_module._preview(
        SimpleNamespace(
            preview_command="dataset",
            host="127.0.0.1",
            port=8765,
            max_fps=30,
            open_browser=False,
            dataset="highD",
            folder=Path("data/highD"),
            file="11",
            osm=Path("map.osm"),
            map_config="highD_1",
            lanelet2=True,
            frames=5,
            start_time_ms=100,
            ids=[1],
            follow_id=1,
            perception_range=50,
            loop=True,
        )
    )
    with pytest.raises(SystemExit):
        cli_module._preview(SimpleNamespace(preview_command=None))

    assert (
        "start_process",
        ("127.0.0.1", 8765, True, 30, False, tmp_path / "frontend.pid"),
    ) in calls
    assert ("run_server", ("0.0.0.0", 9000, False, 60, True)) in calls
    assert ("stop", tmp_path / "frontend.pid") in calls
    assert any(call[0] == "preview_demo" for call in calls)
    assert any(call[0] == "preview_map" for call in calls)
    assert any(call[0] == "preview_dataset" for call in calls)


def test_cli_main_dispatch(monkeypatch):

    calls = []
    handlers = {
        "start": lambda args: calls.append("start"),
        "stop": lambda args: calls.append("stop"),
        "status": lambda args: calls.append("status"),
        "preview": lambda args: calls.append("preview"),
    }
    monkeypatch.setattr(cli_module, "_start", handlers["start"])
    monkeypatch.setattr(cli_module, "_stop", handlers["stop"])
    monkeypatch.setattr(cli_module, "_status", handlers["status"])
    monkeypatch.setattr(cli_module, "_preview", handlers["preview"])

    commands = iter(["start", "stop", "status", "preview", None, None])

    def fake_parse_args(argv=None):
        command = next(commands)
        calls.append(("parse", argv, command))
        return SimpleNamespace(command=command)

    monkeypatch.setattr(cli_module, "parse_args", fake_parse_args)

    cli_module.main([])
    cli_module.main([])
    cli_module.main([])
    cli_module.main([])
    cli_module.main([])

    assert calls == [
        ("parse", [], "start"),
        "start",
        ("parse", [], "stop"),
        "stop",
        ("parse", [], "status"),
        "status",
        ("parse", [], "preview"),
        "preview",
        ("parse", [], None),
        ("parse", ["--help"], None),
    ]


def test_levelx_preview_resolves_map_config_from_recording():
    name, config = preview.resolve_levelx_map_config("highD", "11")

    assert name == "highD_1"
    assert config["osm_file"] == "highD_1.osm"


def test_resolve_osm_path_official_levelx_maps_layout(tmp_path, monkeypatch):
    """levelXdata ships maps as <dataset>/maps/lanelet2/<location>_<site>.osm."""
    # The resolver prefers repo-bundled maps under cwd; chdir so a checked-out
    # tactics2d/data (present on CI) cannot shadow the official layout under test.
    monkeypatch.chdir(tmp_path)
    maps_dir = tmp_path / "exiD" / "maps" / "lanelet2"
    maps_dir.mkdir(parents=True)
    osm = maps_dir / "0_cologne_butzweiler.osm"
    osm.write_text("<osm/>")
    folder = tmp_path / "exiD" / "data"
    folder.mkdir()

    resolved = preview.resolve_levelx_osm_path("exiD", folder, {"osm_file": "exiD_0.osm"})

    assert resolved == osm.resolve()


def _write_nuplan_db(path, location="sg-one-north", stamps_ms=(0, 50, 99)):
    """Create a minimal NuPlan sqlite log covering the tables the parser reads."""
    import sqlite3

    epoch_us = int(dataset_parser.NuPlanParser._DATETIME * 1000)
    connection = sqlite3.connect(path)
    connection.executescript(
        """
        CREATE TABLE log (location TEXT);
        CREATE TABLE category (token BLOB, name TEXT);
        CREATE TABLE track (token BLOB, category_token BLOB, width REAL, length REAL, height REAL);
        CREATE TABLE lidar_pc (token BLOB, timestamp INTEGER);
        CREATE TABLE lidar_box (
            track_token BLOB, lidar_pc_token BLOB, x REAL, y REAL, z REAL,
            width REAL, length REAL, height REAL, yaw REAL,
            vx REAL, vy REAL, vz REAL, confidence REAL
        );
        """
    )
    connection.execute("INSERT INTO log VALUES (?)", (location,))
    connection.execute("INSERT INTO category VALUES (?, ?)", (b"cat0", "vehicle"))
    connection.execute("INSERT INTO track VALUES (?, ?, 2.0, 4.5, 1.6)", (b"trk0", b"cat0"))
    connection.execute("INSERT INTO category VALUES (?, ?)", (b"cat1", "traffic_cone"))
    connection.execute("INSERT INTO track VALUES (?, ?, 0.4, 0.4, 0.8)", (b"trk1", b"cat1"))
    for index, stamp in enumerate(stamps_ms):
        pc_token = f"pc{index}".encode()
        connection.execute(
            "INSERT INTO lidar_pc VALUES (?, ?)", (pc_token, epoch_us + stamp * 1000)
        )
        connection.execute(
            "INSERT INTO lidar_box VALUES (?, ?, ?, ?, 0, 2.0, 4.5, 1.6, 0.1, 1.0, 0.0, 0.0, 0.9)",
            (b"trk0", pc_token, 365000.0 + index, 143000.0),
        )
        connection.execute(
            "INSERT INTO lidar_box VALUES (?, ?, ?, ?, 0, 0.4, 0.4, 0.8, 0.0, 0.0, 0.0, 0.0, 0.9)",
            (b"trk1", pc_token, 365005.0, 143005.0),
        )
    connection.commit()
    connection.close()


def _fake_nuplan_map():
    """Build a small map in UTM-scale coordinates like a NuPlan geopackage."""
    from shapely.geometry import LineString, Polygon

    from tactics2d.map.element import Area, Junction, Map, RoadLine

    map_ = Map(name="fake-nuplan")
    map_.add_area(
        Area(
            id_="2",
            geometry=Polygon(
                [(364900, 142900), (365100, 142900), (365100, 143100), (364900, 143100)]
            ),
            subtype="drivable_area",
        )
    )
    map_.add_roadline(
        RoadLine(
            id_="1",
            geometry=LineString([(364900, 142950), (365100, 142950)]),
            type_="line_thin",
            subtype="solid",
        )
    )
    map_.add_junction(
        Junction(
            id_="3", custom_tags={"shape": [(364950, 142950), (365050, 142950), (365000, 143050)]}
        )
    )
    return map_


def test_discover_nuplan_datasets_official_layout(monkeypatch, tmp_path):
    cache = tmp_path / "nuPlan" / "data" / "cache" / "mini"
    cache.mkdir(parents=True)
    (cache / "b.db").write_bytes(b"")
    (cache / "a.db").write_bytes(b"")
    monkeypatch.setenv(preview.DATA_ROOT_ENV, str(tmp_path))

    catalog = preview.discover_nuplan_datasets()

    assert catalog == [
        {
            "dataset": "NuPlan",
            "folder": str((tmp_path / "nuPlan" / "data" / "cache").resolve()),
            "files": ["mini/a.db", "mini/b.db"],
        }
    ]


def test_resolve_nuplan_maps_root_official_layout(monkeypatch, tmp_path):
    monkeypatch.delenv(preview.DATA_ROOT_ENV, raising=False)
    gpkg = tmp_path / "nuPlan" / "maps" / "sg-one-north" / "9.17.1964" / "map.gpkg"
    gpkg.parent.mkdir(parents=True)
    gpkg.write_bytes(b"")
    folder = tmp_path / "nuPlan" / "data" / "cache"
    folder.mkdir(parents=True)

    assert preview.resolve_nuplan_maps_root(folder) == (tmp_path / "nuPlan" / "maps").resolve()

    empty = tmp_path / "elsewhere"
    empty.mkdir()
    with pytest.raises(FileNotFoundError):
        preview.resolve_nuplan_maps_root(empty)


def test_shift_map_origin_translates_map_and_participants():
    from shapely.geometry import Point, box

    from tactics2d.map.element import Node, Regulatory

    map_ = _fake_nuplan_map()
    map_.add_node(Node("n", 365010, 143020))
    stop = Regulatory(
        "stop",
        subtype="stop_line",
        position=Point(365010, 143020),
        custom_tags={"geometry": box(365009, 143018, 365011, 143022)},
    )
    map_.add_regulatory(stop)
    assert "n" in map_.query_point((365010, 143020))

    origin = preview._shift_map_origin(map_)

    assert origin == (365000.0, 143000.0)
    assert map_.boundary == (-100.0, 100.0, -100.0, 100.0)
    assert map_.roadlines["1"].geometry.coords[0] == (-100.0, -50.0)
    assert map_.junctions["3"].custom_tags["shape"][0] == (-50.0, -50.0)
    assert "n" in map_.query_point((10, 20))
    assert "n" not in map_.query_point((365010, 143020))
    assert stop.position.equals(Point(10, 20))
    assert stop.custom_tags["geometry"].equals(box(9, 18, 11, 22))
    map_.add_node(Node("extra", -101, 0))
    assert map_.boundary == (-101, 100, -100, 100)

    from tactics2d.participant.element import Vehicle
    from tactics2d.participant.trajectory import State, Trajectory

    vehicle = Vehicle(id_=1, type_="vehicle", trajectory=Trajectory(id_=1), length=4.5, width=2.0)
    vehicle.trajectory.add_state(State(frame=0, x=365010.0, y=143020.0, heading=0.0))
    preview._shift_participants({1: vehicle}, origin)

    assert vehicle.trajectory.get_state(0).location == (10.0, 20.0)


@pytest.mark.parametrize("explicit", [True, False])
@pytest.mark.parametrize("cached", [True, False])
def test_shift_map_origin_keeps_centerline_in_lane_frame(explicit, cached):
    from shapely.geometry import LineString

    from tactics2d.map.element import Lane

    map_ = _fake_nuplan_map()

    def boundary(y):
        return LineString([(365000, y), (365010, y)])

    center = (
        LineString([(365000, 143000), (365005, 143001), (365010, 143000)]) if explicit else None
    )
    lane = Lane("lane", boundary(143002), boundary(142998), centerline=center)
    map_.add_lane(lane)
    if cached:
        lane.centerline()
        lane.centerline(0.5)

    preview._shift_map_origin(map_)

    assert (lane.explicit_centerline is not None) == explicit
    assert lane.left_side.coords[0] == (0, 2)
    for spacing in (10.0, 0.5):
        line = lane.centerline(spacing)
        assert line.coords[0] == (0, 0)
        assert line.coords[-1] == (10, 0)
        if explicit:
            assert line.coords[1] == (5, 1)


def test_bev_camera_renders_other_participants():
    from shapely.geometry import Point

    from tactics2d.participant.element import Other
    from tactics2d.participant.trajectory import State, Trajectory

    cone = Other(id_=1, type_="traffic_cone", trajectory=Trajectory(id_=1), length=0.4, width=0.4)
    cone.trajectory.add_state(State(frame=0, x=5.0, y=6.0, heading=0.3))
    # Keep the generic marker for an Other with the default type and no dimensions.
    marker = Other(id_=2, trajectory=Trajectory(id_=2))
    marker.trajectory.add_state(State(frame=0, x=-3.0, y=4.0, heading=0.0))

    camera = sensor_module.BEVCamera(0, preview._blank_map("blank"), perception_range=30)
    geometry_data, _, participant_id_set = camera.update(
        frame=0, participants={1: cone, 2: marker}, participant_ids=[1, 2], position=Point(0, 0)
    )

    payloads = {p["id"]: p for p in geometry_data["participant_data"]["participants"]}
    assert participant_id_set == {1, 2}
    assert payloads[1]["shape"] == "polygon"
    assert payloads[1]["type"] == "traffic_cone"
    assert payloads[1]["position"] == [5.0, 6.0]
    assert payloads[1]["rotation"] == 0.3
    assert payloads[2]["shape"] == "circle"
    assert payloads[2]["type"] == "other"
    assert payloads[2]["position"] == [-3.0, 4.0]
    assert payloads[2]["radius"] == 0.5


def test_nuplan_includes_the_last_millisecond_of_an_observation(tmp_path):
    _write_nuplan_db(tmp_path / "log.db", stamps_ms=(49.999, 50.999, 51))
    result = dataset_parser.NuPlanParser().parse_trajectory("log.db", tmp_path, (50, 50))
    assert isinstance(result, dataset_parser.TrajectoryParseResult)
    participants, interval = result
    assert interval == (50, 50)
    assert len(participants) == 2
    assert all(actor.trajectory.frames == [50] for actor in participants.values())


def test_load_nuplan_preview_scene_synthetic(monkeypatch, tmp_path):
    import orjson

    cache = tmp_path / "nuPlan" / "data" / "cache" / "mini"
    cache.mkdir(parents=True)
    _write_nuplan_db(cache / "log.db")
    gpkg = tmp_path / "nuPlan" / "maps" / "sg-one-north" / "9.17.1964" / "map.gpkg"
    gpkg.parent.mkdir(parents=True)
    gpkg.write_bytes(b"")

    monkeypatch.setattr(
        dataset_parser.NuPlanParser, "parse_map", lambda self, file, folder=None: _fake_nuplan_map()
    )

    scene = preview.load_nuplan_preview_scene(
        folder=tmp_path / "nuPlan" / "data" / "cache", file="mini/log.db", frames=2
    )

    # The third sweep (99 ms) falls outside the two-frame window.
    assert scene.frame_ids == [0, 50]
    assert scene.actual_time_range == (0, 50)
    assert scene.sensor_id == "NuPlan-log"
    assert scene.follow_id is not None

    sensor = scene.sensor_for_frame(scene.frame_ids[0])
    orjson.dumps(sensor)
    # Trajectories follow the map into origin-local coordinates.
    assert abs(sensor["position"][0]) <= 200
    assert abs(sensor["position"][1]) <= 200
    road_types = {element["type"] for element in sensor["map_data"]["road_elements"]}
    assert "drivable_area" in road_types
    participant_types = {element["type"] for element in sensor["participant_data"]["participants"]}
    assert "traffic_cone" in participant_types


def test_load_preview_scene_dispatches_stamped_datasets(monkeypatch, tmp_path):
    calls = {}

    def fake_loader(**kwargs):
        calls.update(kwargs)
        return "stamped-scene"

    monkeypatch.setattr(preview, "load_dataset_preview_scene", fake_loader)

    scene = asyncio.run(
        server_module._load_preview_scene(
            {"dataset": "nuplan", "folder": str(tmp_path), "file": "mini/a.db", "frames": 12}
        )
    )

    assert scene == "stamped-scene"
    assert calls["dataset"] == "nuplan"
    assert calls["file"] == "mini/a.db"
    assert calls["frames"] == 12

    assert preview.is_stamped_dataset("NGSIM")
    assert preview.is_stamped_dataset("driveinsightd")
    assert not preview.is_stamped_dataset("highD")


def test_discover_stamped_dataset_layouts(monkeypatch, tmp_path):
    """Every non-LevelX dataset family is discovered from its official layout."""
    (tmp_path / "NGSIM" / "I-80").mkdir(parents=True)
    (tmp_path / "NGSIM" / "I-80" / "trajectories-0500-0515.csv").touch()

    scenario = (
        tmp_path / "INTERACTION-Dataset-DR-v1_2" / "recorded_trackfiles" / "DR_DEU_Merging_MT"
    )
    scenario.mkdir(parents=True)
    (scenario / "vehicle_tracks_000.csv").touch()
    (scenario / "vehicle_tracks_007.csv").touch()

    (tmp_path / "DLP" / "data").mkdir(parents=True)
    (tmp_path / "DLP" / "data" / "DJI_0012_frames.json").touch()

    (tmp_path / "CitySim" / "Intersection A").mkdir(parents=True)
    (tmp_path / "CitySim" / "Intersection A" / "trajectory.csv").touch()

    (tmp_path / "Argoverse2" / "val" / "scenario-uuid-1").mkdir(parents=True)
    (tmp_path / "Argoverse2" / "val" / "scenario-uuid-1" / "scenario_1.parquet").touch()

    (tmp_path / "DriveInsightD").mkdir()
    (tmp_path / "DriveInsightD" / "42_scenario.xosc").touch()

    (tmp_path / "WOMD").mkdir()
    _write_womd_shard(tmp_path / "WOMD" / "sample.tfrecord")

    monkeypatch.setenv(preview.DATA_ROOT_ENV, str(tmp_path))

    catalog = {entry["dataset"]: entry for entry in preview.discover_stamped_datasets()}

    assert catalog["NGSIM"]["files"] == ["I-80/trajectories-0500-0515.csv"]
    assert catalog["INTERACTION"]["files"] == ["DR_DEU_Merging_MT/0", "DR_DEU_Merging_MT/7"]
    assert catalog["DLP"]["files"] == [12]
    assert catalog["CitySim"]["files"] == ["Intersection A/trajectory.csv"]
    assert catalog["Argoverse2"]["files"] == ["val/scenario-uuid-1"]
    assert catalog["DriveInsightD"]["files"] == ["42"]
    # Small WOMD shards are enumerated per scenario.
    assert catalog["WOMD"]["files"] == ["sample.tfrecord/aaaa1111", "sample.tfrecord/bbbb2222"]


def _write_moving_vehicle_csv(path, header, row_format, count=12):
    lines = [header]
    for vehicle_id in (1, 2):
        for step in range(count):
            lines.append(row_format.format(vid=vehicle_id, step=step))
    path.write_text("\n".join(lines) + "\n")


def test_load_ngsim_preview_scene_synthetic(tmp_path):
    import orjson

    folder = tmp_path / "NGSIM" / "I-80"
    folder.mkdir(parents=True)
    # State-plane feet: 1.8e6 m scale after the parser's 0.3048 conversion.
    _write_moving_vehicle_csv(
        folder / "trajectories-0500-0515.csv",
        "Vehicle_ID,Frame_ID,Global_X,Global_Y,v_Vel,v_Acc,v_Length,v_Width",
        "{vid},{step},{x},6000000.0,30.0,0.0,14.7,6.2".format(
            vid="{vid}", step="{step}", x="{x}"
        ).replace("{x}", "60000{step}0.0"),
    )

    scene = preview.load_ngsim_preview_scene(
        folder=tmp_path / "NGSIM", file="I-80/trajectories-0500-0515.csv", frames=10
    )

    assert scene.dataset_name == "NGSIM"
    assert len(scene.frame_ids) == 10
    sensor = scene.sensor_for_frame(scene.frame_ids[0])
    orjson.dumps(sensor)
    # Coordinates are shifted near the origin and headings derived from motion.
    assert abs(sensor["position"][0]) < 1e4
    state = scene.participants[1].trajectory.get_state(scene.frame_ids[1])
    assert abs(state.heading) < 0.1  # moving in +x

    trimmed = preview.load_ngsim_preview_scene(
        folder=tmp_path / "NGSIM",
        file="I-80/trajectories-0500-0515.csv",
        frames=3,
        start_time_ms=151,
    )
    assert trimmed.frame_ids == [200, 300, 400]


def test_load_ngsim_preview_scene_builds_gis_base_map(tmp_path):
    import geopandas
    import pyogrio
    from shapely.geometry import LineString

    folder = tmp_path / "NGSIM" / "I-80"
    folder.mkdir(parents=True)
    _write_moving_vehicle_csv(
        folder / "trajectories-0500-0515.csv",
        "Vehicle_ID,Frame_ID,Global_X,Global_Y,v_Vel,v_Acc,v_Length,v_Width",
        "{vid},{step},{x},6000000.0,30.0,0.0,14.7,6.2".format(
            vid="{vid}", step="{step}", x="{x}"
        ).replace("{x}", "60000{step}0.0"),
    )
    gis = folder / "gis-files"
    gis.mkdir()
    # Coordinates in state-plane feet like the trajectory Global_X/Y columns.
    layer = geopandas.GeoDataFrame(
        {
            "TYPE": ["Arterial", "Detector", "Highway"],
            "geometry": [
                LineString([(5999500, 6000000), (6000500, 6000000)]),  # near trajectory
                LineString([(5999500, 6000100), (6000500, 6000100)]),  # skipped by TYPE
                LineString([(7000000, 7000000), (7000500, 7000000)]),  # clipped away
            ],
        }
    )
    pyogrio.write_dataframe(layer, gis / "streets.shp")
    # Camera layers are skipped entirely.
    pyogrio.write_dataframe(layer.head(1), gis / "camera-coverage.shp")

    scene = preview.load_ngsim_preview_scene(
        folder=tmp_path / "NGSIM", file="I-80/trajectories-0500-0515.csv", frames=10
    )

    assert len(scene.map_.roadlines) == 1
    sensor = scene.sensor_for_frame(scene.frame_ids[0])
    lines = [e for e in sensor["map_data"]["road_elements"] if e["shape"] == "line"]
    assert len(lines) == 1
    # Dark stroke: NGSIM base-map lines sit on the near-white scene background.
    assert lines[0]["color"] == "dark-gray"
    # The clipped drawing follows the trajectory into origin-local coordinates.
    assert all(abs(x) < 1e4 and abs(y) < 1e4 for x, y in lines[0]["geometry"])


def test_load_interaction_preview_scene_synthetic(monkeypatch, tmp_path):
    import orjson

    scenario = tmp_path / "recorded_trackfiles" / "DR_DEU_Merging_MT"
    scenario.mkdir(parents=True)
    _write_moving_vehicle_csv(
        scenario / "vehicle_tracks_000.csv",
        "track_id,timestamp_ms,agent_type,length,width,x,y,vx,vy,psi_rad",
        "{vid},{step}00,car,4.5,2.0,10{step}.0,50.0,10.0,0.0,0.0",
        count=10,
    )
    monkeypatch.setattr(
        preview, "_resolve_config_osm_map", lambda dataset, folder, name: _fake_nuplan_map()
    )

    scene = preview.load_interaction_preview_scene(
        folder=tmp_path / "recorded_trackfiles", file="DR_DEU_Merging_MT/0", frames=8
    )

    assert scene.dataset_name == "INTERACTION"
    assert len(scene.frame_ids) == 8
    orjson.dumps(scene.sensor_for_frame(scene.frame_ids[0]))

    with pytest.raises(ValueError):
        preview.load_interaction_preview_scene(
            folder=tmp_path / "recorded_trackfiles", file="0", frames=8
        )


def test_load_dlp_preview_scene_synthetic(monkeypatch, tmp_path):
    import orjson

    folder = tmp_path / "DLP" / "data"
    folder.mkdir(parents=True)
    frames = {}
    instances = {}
    for step in range(8):
        instance_token = f"inst{step}"
        frames[f"frame{step}"] = {"timestamp": step * 0.04, "instances": [instance_token]}
        instances[instance_token] = {
            "instance_token": instance_token,
            "agent_token": "agent0",
            "coords": [10.0 + step, 20.0],
            "heading": 0.0,
            "speed": 5.0,
            "acceleration": [0.0, 0.0],
        }
    agents = {"agent0": {"agent_token": "agent0", "type": "Car", "size": [4.5, 2.0]}}
    (folder / "DJI_0001_frames.json").write_text(json.dumps(frames))
    (folder / "DJI_0001_agents.json").write_text(json.dumps(agents))
    (folder / "DJI_0001_instances.json").write_text(json.dumps(instances))
    obstacles = {
        "obs0": {
            "obstacle_token": "obs0",
            "type": "Undefined",
            "coords": [30.0, 25.0],
            "size": [2.0, 1.0],
            "heading": 0.0,
        }
    }
    (folder / "DJI_0001_obstacles.json").write_text(json.dumps(obstacles))
    monkeypatch.setattr(
        preview, "_resolve_config_osm_map", lambda dataset, folder, name: _fake_nuplan_map()
    )

    scene = preview.load_dlp_preview_scene(folder=folder, file="1", frames=5)

    assert scene.dataset_name == "DLP"
    assert len(scene.frame_ids) == 5
    # Token-keyed participants are renumbered to integers for the renderer.
    assert all(isinstance(key, int) for key in scene.participants)
    assert [p.source_id for p in scene.participants.values()] == ["agent0", "obs0"]
    assert all(key == p.id_ == p.trajectory.id_ for key, p in scene.participants.items())
    orjson.dumps(scene.sensor_for_frame(scene.frame_ids[0]))
    later = scene.sensor_for_frame(scene.frame_ids[1])
    assert any(p["id"] == 1 for p in later["participant_data"]["participants"])

    # Only the static obstacle remains during these three recorded frames.
    for step in (1, 2, 3):
        frames[f"frame{step}"]["instances"] = []
    (folder / "DJI_0001_frames.json").write_text(json.dumps(frames))
    static = preview.load_dlp_preview_scene(folder=folder, file="1", frames=3, start_time_ms=1)
    assert static.frame_ids == [40, 80, 120]
    assert static.actual_time_range == (40, 120)
    assert static.participants[0].trajectory.frames == [40]
    assert static.sensor_for_frame(80)["participant_data"]["participants"][0]["id"] == 0


def test_load_citysim_preview_scene_synthetic(tmp_path):
    import orjson

    folder = tmp_path / "CitySim"
    folder.mkdir()
    header = (
        "carId,frameNum,carCenterXft,carCenterYft,"
        "boundingBox1Xft,boundingBox1Yft,boundingBox2Xft,boundingBox2Yft,"
        "boundingBox3Xft,boundingBox3Yft,boundingBox4Xft,boundingBox4Yft,course,speed"
    )
    _write_moving_vehicle_csv(
        folder / "intersection.csv",
        header,
        "{vid},{step},10{step}.0,50.0,"
        "9{step}.0,45.0,11{step}.0,45.0,11{step}.0,55.0,9{step}.0,55.0,90.0,20.0",
        count=10,
    )

    scene = preview.load_citysim_preview_scene(folder=folder, file="intersection.csv", frames=6)

    assert scene.dataset_name == "CitySim"
    assert len(scene.frame_ids) == 6
    orjson.dumps(scene.sensor_for_frame(scene.frame_ids[0]))


def test_load_argoverse2_preview_scene_synthetic(tmp_path):
    import orjson

    pd = pytest.importorskip("pandas")

    scenario_dir = tmp_path / "Argoverse2" / "val" / "uuid-1"
    scenario_dir.mkdir(parents=True)
    rows = []
    # The longer track starts after the six-frame preview ends.
    for track_id, steps in (("AV", range(6)), ("1234", range(6, 16))):
        for step in steps:
            rows.append(
                {
                    "track_id": track_id,
                    "object_type": "vehicle",
                    "timestep": step,
                    "position_x": 3000.0 + step,
                    "position_y": 1500.0,
                    "heading": 0.0,
                    "velocity_x": 10.0,
                    "velocity_y": 0.0,
                }
            )
    pd.DataFrame(rows).to_parquet(scenario_dir / "scenario_uuid-1.parquet", engine="fastparquet")
    map_data = {
        "drivable_areas": {
            "1": {
                "id": 1,
                "area_boundary": [
                    {"x": 2990.0, "y": 1490.0},
                    {"x": 3020.0, "y": 1490.0},
                    {"x": 3020.0, "y": 1510.0},
                    {"x": 2990.0, "y": 1510.0},
                ],
            }
        }
    }
    (scenario_dir / "log_map_archive_uuid-1.json").write_text(json.dumps(map_data))

    scene = preview.load_argoverse2_preview_scene(
        folder=tmp_path / "Argoverse2", file="val/uuid-1", frames=6
    )

    assert scene.dataset_name == "Argoverse2"
    assert len(scene.frame_ids) == 6
    # String track ids (including "AV") are renumbered; the original is kept.
    assert all(isinstance(key, int) for key in scene.participants)
    assert {p.source_id for p in scene.participants.values()} == {"AV", "1234"}
    assert scene.participants[scene.follow_id].source_id == "AV"
    orjson.dumps(scene.sensor_for_frame(scene.frame_ids[0]))


def test_load_driveinsightd_preview_scene_synthetic(tmp_path):
    import orjson

    folder = tmp_path / "DriveInsightD"
    folder.mkdir()
    vertices = "".join(
        f'<Vertex time="{step * 0.1:.1f}">'
        f'<Position><WorldPosition x="{100 + step}" y="50" h="0"/></Position>'
        f"</Vertex>"
        for step in range(10)
    )
    (folder / "42_scenario.xosc").write_text(
        f"""<?xml version="1.0"?>
<OpenSCENARIO>
  <Entities>
    <ScenarioObject name="ego">
      <Vehicle vehicleCategory="car"><Dimensions length="4.6" width="1.9" height="1.5"/></Vehicle>
    </ScenarioObject>
  </Entities>
  <Storyboard>
    <ManeuverGroup><Actors><EntityRef entityRef="ego"/></Actors>{vertices}</ManeuverGroup>
  </Storyboard>
</OpenSCENARIO>
"""
    )

    scene = preview.load_driveinsightd_preview_scene(folder=folder, file="42", frames=7)

    assert scene.dataset_name == "DriveInsightD"
    assert len(scene.frame_ids) == 7
    # Name-keyed participants are renumbered; no map ships with the scenario.
    assert list(scene.participants) == [0]
    assert scene.participants[0].source_id == "ego"
    orjson.dumps(scene.sensor_for_frame(scene.frame_ids[0]))


def _write_womd_shard(path, scenario_ids=("aaaa1111", "bbbb2222")):
    """Write a minimal WOMD tfrecord shard: two moving vehicles and a tiny map."""
    import struct

    from tfrecord.writer import TFRecordWriter

    from tactics2d.dataset_parser.womd_proto import scenario_pb

    with path.open("wb") as shard:
        for index, scenario_id in enumerate(scenario_ids):
            scenario = scenario_pb.Scenario()
            scenario.scenario_id = scenario_id
            scenario.timestamps_seconds.extend([step * 0.1 for step in range(10)])
            for track_id in (1, 2):
                track = scenario.tracks.add()
                track.id = track_id
                track.object_type = 1  # vehicle
                for step in range(10):
                    state = track.states.add()
                    state.center_x = 1000.0 + index * 100 + step * (1.0 + track_id)
                    state.center_y = 500.0 + track_id * 5.0
                    state.heading = 0.0
                    state.velocity_x = 10.0
                    state.velocity_y = 0.0
                    state.length = 4.5
                    state.width = 2.0
                    state.height = 1.6
                    state.valid = True
            roadline = scenario.map_features.add()
            roadline.id = 7
            roadline.road_line.type = 2  # solid white
            for x in (990.0, 1150.0):
                point = roadline.road_line.polyline.add()
                point.x = x
                point.y = 495.0
            crossing = scenario.map_features.add()
            crossing.id = 8
            for x, y in ((1000, 490), (1010, 490), (1010, 510), (1000, 510)):
                point = crossing.crosswalk.polygon.add()
                point.x = x
                point.y = y

            record = scenario.SerializeToString()
            length_bytes = struct.pack("<Q", len(record))
            shard.write(length_bytes)
            shard.write(TFRecordWriter.masked_crc(length_bytes))
            shard.write(record)
            shard.write(TFRecordWriter.masked_crc(record))


def test_womd_catalog_stops_at_display_limit(monkeypatch, tmp_path):
    shard = tmp_path / "WOMD" / "sample.tfrecord"
    shard.parent.mkdir()
    _write_womd_shard(shard, ("first",))
    with shard.open("ab") as handle:
        handle.write(b"truncated")
    monkeypatch.setenv(preview.DATA_ROOT_ENV, str(tmp_path))
    monkeypatch.setattr(preview, "_WOMD_MAX_SCENARIOS_PER_SHARD", 1)

    assert preview.discover_womd_datasets()[0]["files"] == ["sample.tfrecord/first"]


def test_load_womd_preview_scene_synthetic(tmp_path):
    import orjson

    shard_dir = tmp_path / "WOMD" / "training"
    shard_dir.mkdir(parents=True)
    shard = "training/sample.tfrecord-00000-of-00001"
    _write_womd_shard(tmp_path / "WOMD" / shard)

    scene = preview.load_womd_preview_scene(
        folder=tmp_path / "WOMD", file=f"{shard}/bbbb2222", frames=8
    )

    assert scene.dataset_name == "WOMD"
    assert len(scene.frame_ids) == 8
    assert scene.frame_ids[0] == 0
    assert sorted(scene.participants) == [1, 2]
    # The second scenario's coordinates confirm scenario selection by id.
    assert scene.participants[1].trajectory.get_state(0).x == pytest.approx(1100.0)
    sensor = scene.sensor_for_frame(scene.frame_ids[0])
    orjson.dumps(sensor)
    shapes = {element["shape"] for element in sensor["map_data"]["road_elements"]}
    assert shapes == {"line", "polygon"}  # road_line + crosswalk

    # A bare shard path previews the first scenario.
    first = preview.load_womd_preview_scene(folder=tmp_path / "WOMD", file=shard, frames=5)
    assert first.participants[1].trajectory.get_state(0).x == pytest.approx(1000.0)

    # start_time_ms trims leading frames from the fixed scenario window.
    trimmed = preview.load_womd_preview_scene(
        folder=tmp_path / "WOMD", file=shard, frames=8, start_time_ms=300
    )
    assert trimmed.frame_ids[0] == 300

    with pytest.raises(FileNotFoundError):
        preview.load_womd_preview_scene(folder=tmp_path / "WOMD", file="missing.tfrecord")


def test_levelx_preview_option_and_path_helpers(monkeypatch, tmp_path):

    fake_configs = [
        ("ignored", {"name": "no dataset"}),
        (
            "highD_1",
            {
                "dataset": "highD",
                "osm_file": "highD_1.osm",
                "trajectory_files": [11],
                "name": "HighD location 1",
            },
        ),
    ]
    monkeypatch.setattr(preview, "iter_map_configs", lambda: iter(fake_configs))

    assert preview.canonical_levelx_dataset("HIGHd") == "highD"
    with pytest.raises(KeyError):
        preview.canonical_levelx_dataset("missing")

    assert preview.extract_levelx_file_id(7) == 7
    assert preview.extract_levelx_file_id("recording_011_tracks.csv") == 11
    with pytest.raises(ValueError):
        preview.extract_levelx_file_id("tracks.csv")

    options = preview.list_levelx_preview_options()
    assert options["map_configs"] == [
        {
            "name": "highD_1",
            "dataset": "highD",
            "osm_file": "highD_1.osm",
            "trajectory_files": [11],
            "description": "HighD location 1",
        }
    ]

    name, config = preview.resolve_levelx_map_config("highD", "11", map_config="highd_1")
    assert name == "highD_1"
    assert config["osm_file"] == "highD_1.osm"

    name, _ = preview.resolve_levelx_map_config("highD", "11", osm_path=Path("HIGHD_1.osm"))
    assert name == "highD_1"

    assert preview.resolve_levelx_map_config("highD", "99") == (None, None)

    explicit_osm = tmp_path / "explicit.osm"
    explicit_osm.write_text("<osm />", encoding="utf-8")
    assert preview.resolve_levelx_osm_path("highD", tmp_path, None, explicit_osm) == explicit_osm

    folder = tmp_path / "recordings"
    folder.mkdir()
    discovered_osm = tmp_path / "map" / "local_test.osm"
    discovered_osm.parent.mkdir()
    discovered_osm.write_text("<osm />", encoding="utf-8")
    assert (
        preview.resolve_levelx_osm_path("highD", folder, {"osm_file": "local_test.osm"})
        == discovered_osm.resolve()
    )

    with pytest.raises(ValueError):
        preview.resolve_levelx_osm_path("highD", folder, None)
    with pytest.raises(FileNotFoundError):
        preview.resolve_levelx_osm_path("highD", folder, {"osm_file": "missing.osm"})


@pytest.fixture
def levelx_follow_scene():
    from tactics2d.map.element import Map
    from tactics2d.participant.element import Vehicle
    from tactics2d.participant.trajectory import State

    map_ = Map("levelx")
    first = Vehicle(1, length=4.0, width=2.0)
    for frame in range(0, 200, 40):
        first.add_state(State(frame, x=1, y=2, heading=0.5))
    target = Vehicle(0, length=4.0, width=2.0)
    target.add_state(State(40, x=8, y=9, heading=1.2))
    target.add_state(State(160, x=12, y=10, heading=1.4))
    return preview.LevelXPreviewScene(
        dataset_name="highD",
        file_id=11,
        sensor_id="sensor",
        actual_time_range=(0, 200),
        map_=map_,
        camera=sensor_module.BEVCamera(0, map_, perception_range=88),
        participants={1: first, 0: target},
        fallback_position=(3, 4),
        follow_id=0,
    )


def test_levelx_preview_holds_camera_pose_during_follow_gap(levelx_follow_scene):
    scene = levelx_follow_scene
    sensor = scene.sensor_for_frame(40)
    assert sensor["position"] == [8, 9]
    assert sensor["yaw"] == 1.2
    assert sensor["perception_range"] == 88

    # The next observation is closer, but the camera must hold the last known pose.
    gap = scene.sensor_for_frame(120)
    assert gap["frame"] == 120
    assert gap["position"] == [8, 9]
    assert gap["yaw"] == 1.2
    assert set(gap["participant_data"]["participant_id_to_remove"]) == {0, 0.5}
    assert {p["id"] for p in gap["participant_data"]["participants"]} == {1, 1.5}

    resumed = scene.sensor_for_frame(160)
    assert resumed["position"] == [12, 10]
    assert resumed["yaw"] == 1.4
    assert set(resumed["participant_data"]["participant_id_to_create"]) == {0, 0.5}


def test_levelx_preview_seeks_across_follow_track_boundaries(levelx_follow_scene):
    scene = levelx_follow_scene
    assert list(scene.iter_frames()) == [0, 40, 80, 120, 160, 200]
    after = scene.sensor_for_frame(200)
    assert after["position"] == [12, 10]
    assert after["yaw"] == 1.4
    assert after["participant_data"]["participants"] == []

    before = scene.sensor_for_frame(0)
    assert before["position"] == [8, 9]
    assert before["yaw"] == 1.2
    assert {p["id"] for p in before["participant_data"]["participants"]} == {1, 1.5}


def test_levelx_preview_without_follow_target(levelx_follow_scene):
    scene = levelx_follow_scene
    scene.follow_id = None
    sensor = scene.sensor_for_frame(0)
    assert sensor["position"] == [1, 2]
    assert sensor["yaw"] == 0.5

    sensor = scene.sensor_for_frame(200)
    assert sensor["position"] == [3, 4]
    assert sensor["yaw"] == 0
    assert sensor["participant_data"]["participants"] == []
    assert set(sensor["participant_data"]["participant_id_to_remove"]) == {1, 1.5}


def test_load_levelx_preview_scene_uses_parser_outputs(monkeypatch, tmp_path):

    calls = {}

    class FakeLevelXParser:
        def __init__(self, dataset_name):
            calls["dataset_name"] = dataset_name

        def get_time_range(self, file_id, folder):
            calls["get_time_range"] = (file_id, folder)
            return (1000, 2000)

        def parse_trajectory(self, file_id, folder, time_range, ids):
            calls["parse_trajectory"] = (file_id, folder, time_range, ids)
            return ({3: SimpleNamespace()}, time_range)

    class FakeOSMParser:
        def __init__(self, lanelet2):
            calls["lanelet2"] = lanelet2

        def parse(self, path, configs):
            calls["osm_parse"] = (path, configs)
            return SimpleNamespace(boundary=(0, 10, 0, 20))

    class FakeBEVCamera:
        def __init__(self, id_, map_, perception_range):
            calls["camera"] = (id_, map_, perception_range)
            self.max_perception_distance = perception_range

    monkeypatch.setattr(dataset_parser, "LevelXParser", FakeLevelXParser)
    monkeypatch.setattr(map_parser, "OSMParser", FakeOSMParser)
    monkeypatch.setattr(sensor_module, "BEVCamera", FakeBEVCamera)
    monkeypatch.setattr(preview, "resolve_levelx_map_config", lambda *args: ("custom", {"k": "v"}))

    osm_path = tmp_path / "map.osm"
    osm_path.write_text("<osm />", encoding="utf-8")
    scene = preview.load_levelx_preview_scene(
        dataset="highD",
        folder=tmp_path,
        file="11",
        osm_path=osm_path,
        lanelet2=False,
        frames=3,
        start_time_ms=900,
        ids=[3],
        follow_id=3,
        perception_range=33,
    )

    assert scene.sensor_id == "highD-11"
    assert scene.actual_time_range == (1000, 1080)
    assert scene.fallback_position == (5, 10)
    assert scene.follow_id == 3
    assert calls["dataset_name"] == "highD"
    assert calls["parse_trajectory"][2] == (1000, 1080)
    assert calls["parse_trajectory"][3] == [3]
    assert calls["lanelet2"] is False
    assert calls["camera"][2] == 33


def test_load_levelx_preview_scene_rejects_empty_recording(monkeypatch, tmp_path):

    class EmptyLevelXParser:
        def __init__(self, dataset_name):
            pass

        def get_time_range(self, file_id, folder):
            return (0, 40)

        def parse_trajectory(self, file_id, folder, time_range, ids):
            return ({}, time_range)

    monkeypatch.setattr(dataset_parser, "LevelXParser", EmptyLevelXParser)
    monkeypatch.setattr(preview, "resolve_levelx_map_config", lambda *args: (None, None))
    monkeypatch.setattr(preview, "resolve_levelx_osm_path", lambda *args: tmp_path / "map.osm")

    with pytest.raises(RuntimeError):
        preview.load_levelx_preview_scene("highD", tmp_path, 11)


def test_stream_levelx_preview_reports_sent_and_dropped_frames(monkeypatch, tmp_path):

    class FakeScene:
        sensor_id = "highD-11"
        actual_time_range = (0, 80)

        def iter_frames(self):
            return [0, 40, 80]

        def sensor_for_frame(self, frame):
            return {"id": "camera", "frame": frame}

    class FakeRenderer:
        base_url = "http://127.0.0.1:8765"

        def __init__(self):
            self.calls = []

        def send_frame(self, sensors, **kwargs):
            self.calls.append((sensors, kwargs))
            if kwargs["frame"] == 40:
                return {"status": "dropped", "dropped_frames": 1}
            return {"status": "ok", "dropped_frames": 2}

    fake_scene = FakeScene()
    fake_renderer = FakeRenderer()
    monkeypatch.setattr(preview, "load_levelx_preview_scene", lambda **kwargs: fake_scene)
    monkeypatch.setattr(
        preview, "ensure_frontend_server", lambda host, port, max_fps, open_browser: fake_renderer
    )
    monkeypatch.setattr(preview.time, "sleep", lambda seconds: None)

    result = preview.stream_levelx_preview(
        "highD", tmp_path, 11, host="0.0.0.0", port=9000, max_fps=20, open_browser=False
    )

    assert result.base_url == fake_renderer.base_url
    assert result.sent_frames == 2
    assert result.dropped_frames == 2
    assert fake_renderer.calls[0][1]["ack_timeout"] == 0.05


def test_frontend_renderer_frame_controls_are_sent():

    renderer = frontend.FrontendRenderer(wait_ack=True, drop_if_busy=True, ack_timeout=0.01)
    payloads = []

    def fake_post(path, payload):
        payloads.append((path, payload))
        return {"status": "ok"}

    renderer._post = fake_post
    renderer.send_frame(
        [{"id": "camera-1"}], frame=5, layout="hierarchical", sensor_id_to_remove=["camera-0"]
    )

    assert payloads[0][0] == "/api/frame"
    assert payloads[0][1]["wait_ack"] is True
    assert payloads[0][1]["drop_if_busy"] is True
    assert payloads[0][1]["sensor_id_to_remove"] == ["camera-0"]


def test_frontend_renderer_preview_dataset_payload():

    renderer = frontend.FrontendRenderer(max_fps=75)
    payloads = []

    def fake_post(path, payload):
        payloads.append((path, payload))
        return {"status": "loading"}

    renderer._post = fake_post
    renderer.preview_dataset(
        dataset="highD",
        folder=Path("data/highD"),
        file="11",
        osm_path=Path("data/highD_map/highD_1.osm"),
        map_config="highD_1",
        frames=120,
        ids=[1, 2],
        follow_id=1,
        loop=True,
    )

    assert payloads[0][0] == "/api/preview/dataset"
    assert payloads[0][1]["folder"] == Path("data/highD")
    assert payloads[0][1]["max_fps"] == 75
    assert payloads[0][1]["loop"] is True
    assert payloads[0][1]["ids"] == [1, 2]


def test_frontend_renderer_preview_controls_call_endpoints():

    renderer = frontend.FrontendRenderer()
    calls = []

    def fake_get(path):
        calls.append(("GET", path, None))
        return {"status": "idle"}

    def fake_post(path, payload):
        calls.append(("POST", path, payload))
        return {"status": "ok"}

    renderer._get = fake_get
    renderer._post = fake_post

    assert renderer.preview_status()["status"] == "idle"
    renderer.pause_preview()
    renderer.resume_preview()
    renderer.stop_preview()
    renderer.preview_demo(max_fps=45)
    renderer.preview_map("data/map.osm", lanelet2=False, map_config="plain")

    assert calls == [
        ("GET", "/api/preview/status", None),
        ("POST", "/api/preview/pause", {}),
        ("POST", "/api/preview/resume", {}),
        ("POST", "/api/preview/stop", {}),
        ("POST", "/api/preview/demo", {"max_fps": 45}),
        (
            "POST",
            "/api/preview/map",
            {"osm_path": "data/map.osm", "lanelet2": False, "map_config": "plain"},
        ),
    ]


def test_frontend_renderer_http_helpers_and_ready_loop(monkeypatch, tmp_path):

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    assert renderer_module._default_pid_file() == tmp_path / "tactics2d" / "frontend.pid"

    class PointLike:
        x = 1
        y = 2

    class ArrayLike:
        def tolist(self):
            return [3, 4]

    assert renderer_module._json_default(Path("map.osm")) == "map.osm"
    assert renderer_module._json_default(PointLike()) == [1, 2]
    assert renderer_module._json_default(ArrayLike()) == [3, 4]
    assert sorted(renderer_module._json_default({2, 1})) == [1, 2]
    with pytest.raises(TypeError):
        renderer_module._json_default(object())

    class FakeHTTPResponse:
        def __init__(self, payload):
            self._payload = payload
            self.status = 200

        def read(self):
            return json.dumps(self._payload).encode("utf-8")

    requests = []

    class FakeConnection:
        def __init__(self, host, port, timeout=None):
            requests.append(("connect", host, port, timeout))
            self._pending = None

        def request(self, method, path, body=None, headers=None):
            requests.append((method, path))
            if body is None:
                self._pending = {"status": "running"}
            else:
                self._pending = {"payload": json.loads(body.decode("utf-8"))}

        def getresponse(self):
            return FakeHTTPResponse(self._pending)

        def close(self):
            pass

    monkeypatch.setattr(renderer_module.http.client, "HTTPConnection", FakeConnection)
    renderer = frontend.FrontendRenderer("localhost", 9999, max_fps=500, timeout=0.2)

    assert renderer.health() == {"status": "running"}
    response = renderer._post(
        "/api/test",
        {"path": Path("map.osm"), "point": PointLike(), "array": ArrayLike(), "ids": {1, 2}},
    )
    assert response["payload"]["path"] == "map.osm"
    assert response["payload"]["point"] == [1, 2]
    assert requests[0] == ("connect", "localhost", 9999, 0.2)
    # The keep-alive connection is opened once and reused across requests.
    assert [entry for entry in requests if entry[0] == "connect"] == [requests[0]]
    renderer.close()

    ready_renderer = frontend.FrontendRenderer()
    ready_renderer.health = lambda: {"status": "running"}
    assert ready_renderer.wait_until_ready(timeout=0.1) is True

    failing_renderer = frontend.FrontendRenderer()

    def fail_health():
        raise url_error.URLError("offline")

    failing_renderer.health = fail_health
    times = iter([0, 0.05, 0.2])
    monkeypatch.setattr(renderer_module.time, "monotonic", lambda: next(times))
    monkeypatch.setattr(renderer_module.time, "sleep", lambda seconds: None)
    assert failing_renderer.wait_until_ready(timeout=0.1) is False


def test_frontend_renderer_process_helpers(monkeypatch, tmp_path):

    popen_calls = []

    class FakeProcess:
        pid = 12345

    def fake_popen(command, **kwargs):
        popen_calls.append((command, kwargs))
        return FakeProcess()

    pid_file = tmp_path / "frontend.pid"
    monkeypatch.setattr(renderer_module.subprocess, "Popen", fake_popen)

    process = renderer_module.start_server_process(
        "0.0.0.0", 9000, demo=True, max_fps=45, open_browser=True, pid_file=pid_file
    )

    assert process.pid == 12345
    assert "--demo" in popen_calls[0][0]
    assert "--open" in popen_calls[0][0]
    assert popen_calls[0][1]["start_new_session"] is True
    assert pid_file.read_text(encoding="utf-8") == "12345"

    killed = []
    monkeypatch.setattr(renderer_module.os, "kill", lambda pid, sig: killed.append((pid, sig)))
    assert renderer_module.stop_server_process(pid_file) == 12345
    assert killed == [(12345, signal.SIGTERM)]
    assert not pid_file.exists()

    with pytest.raises(FileNotFoundError):
        renderer_module.stop_server_process(pid_file)


def test_frontend_server_context_manager(monkeypatch, tmp_path):

    started = []
    stopped = []
    monkeypatch.setattr(
        renderer_module,
        "start_server_process",
        lambda *args, **kwargs: started.append((args, kwargs)) or SimpleNamespace(pid=9),
    )
    monkeypatch.setattr(
        renderer_module, "stop_server_process", lambda pid_file=None: stopped.append(pid_file)
    )
    monkeypatch.setattr(
        renderer_module.FrontendRenderer, "wait_until_ready", lambda self, timeout: True
    )

    pid_file = tmp_path / "frontend.pid"
    with renderer_module.FrontendServer(port=9001, pid_file=pid_file) as renderer:
        assert renderer.port == 9001

    assert started
    assert stopped == [pid_file]

    monkeypatch.setattr(
        renderer_module.FrontendRenderer, "wait_until_ready", lambda self, timeout: False
    )
    with pytest.raises(RuntimeError):
        renderer_module.FrontendServer(port=9002).__enter__()


def test_connection_manager_stale_clients_and_ack_timeout():

    class GoodClient:
        def __init__(self):
            self.messages = []

        async def send_text(self, payload):
            self.messages.append(payload)

    class BrokenClient:
        async def send_text(self, payload):
            raise RuntimeError("closed")

    async def exercise():
        manager = server_module.ConnectionManager()
        good_client = GoodClient()
        manager._clients = [good_client, BrokenClient()]

        delivered = await manager.broadcast({"type": "test"})
        assert delivered == 1
        assert manager.client_count == 1
        assert good_client.messages
        assert await manager.wait_for_ack(99, 0) is False

        wait_task = asyncio.create_task(manager.wait_for_ack(7, 0.1))
        await asyncio.sleep(0)
        manager.record_ack("frame", 7)
        assert await wait_task is True

    asyncio.run(exercise())


def test_server_helper_parsers_and_map_config_errors(monkeypatch):

    assert server_module._optional_int(None) is None
    assert server_module._optional_int("") is None
    assert server_module._optional_int("12") == 12
    assert server_module._optional_path(None) is None
    assert server_module._optional_path("") is None
    assert server_module._optional_path("data") == Path("data")
    assert server_module._parse_ids(None) is None
    assert server_module._parse_ids("") is None
    assert server_module._parse_ids([]) is None
    assert server_module._parse_ids("1, 2,") == [1, 2]
    assert server_module._parse_ids([3, "4"]) == [3, 4]

    monkeypatch.setattr(
        "tactics2d.display.renderers.web.preview.iter_map_configs",
        lambda: iter([("highD_1", {"dataset": "highD"})]),
    )
    assert server_module._map_config_from_name(None) is None
    assert server_module._map_config_from_name("highd_1") == {"dataset": "highD"}
    with pytest.raises(KeyError):
        server_module._map_config_from_name("missing")


def test_server_preview_control_endpoints(monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    async def fake_run_dataset_preview(manager, status, payload, pause_event):
        status.update({"status": "complete", "source": "dataset", "payload_file": payload["file"]})

    monkeypatch.setattr(server_module, "_run_dataset_preview", fake_run_dataset_preview)
    client = TestClient(server_module.create_app())

    assert client.get("/").status_code == 200
    assert client.post("/api/layout", json={"layout": "focus"}).json()["layout"] == "focus"

    demo = client.post("/api/preview/demo", json={"max_fps": 15}).json()
    assert demo["source"] == "demo"

    stopped = client.post("/api/preview/stop", json={}).json()
    assert stopped["status"] == "stopped"

    dataset = client.post(
        "/api/preview/dataset", json={"dataset": "highD", "folder": "data/highD", "file": "11"}
    ).json()
    assert dataset["source"] == "dataset"


def test_server_run_server_and_main(monkeypatch):
    import threading
    import webbrowser

    calls = []

    class FakeTimer:
        def __init__(self, interval, callback):
            calls.append(("timer", interval))
            self.callback = callback

        def start(self):
            calls.append(("timer_start",))
            self.callback()

    fake_uvicorn = SimpleNamespace(
        run=lambda app, host, port, log_level: calls.append(("uvicorn", app, host, port, log_level))
    )
    monkeypatch.setitem(sys.modules, "uvicorn", fake_uvicorn)
    monkeypatch.setattr(threading, "Timer", FakeTimer)
    monkeypatch.setattr(webbrowser, "open", lambda url: calls.append(("open", url)))
    monkeypatch.setattr(
        server_module,
        "create_app",
        lambda demo=False, max_fps=30: {"demo": demo, "max_fps": max_fps},
    )

    server_module.run_server("0.0.0.0", 9000, demo=True, max_fps=55, open_browser=True)
    assert ("open", "http://0.0.0.0:9000/") in calls
    assert ("uvicorn", {"demo": True, "max_fps": 55}, "0.0.0.0", 9000, "info") in calls

    args = server_module._parse_args(
        ["--host", "0.0.0.0", "--port", "9001", "--demo", "--max-fps", "44", "--open"]
    )
    assert args.host == "0.0.0.0"
    assert args.port == 9001
    assert args.demo is True
    assert args.max_fps == 44
    assert args.open_browser is True

    monkeypatch.setattr(server_module, "run_server", lambda *args: calls.append(("main", args)))
    server_module.main(["--host", "127.0.0.1", "--port", "9002"])
    assert ("main", ("127.0.0.1", 9002, False, 30, False)) in calls


def test_run_dataset_preview_updates_status(monkeypatch):

    class FakeScene:
        sensor_id = "highD-11"
        actual_time_range = (0, 40)

        def iter_frames(self):
            return [0, 40]

        def sensor_for_frame(self, frame):
            return {"id": "camera", "frame": frame}

    class FakeManager:
        def __init__(self):
            self.frames = []

        async def publish_frame(self, payload, **kwargs):
            self.frames.append((payload, kwargs))
            if kwargs["frame_id"] == 40:
                return {"status": "dropped", "dropped_frames": 1}
            return {"status": "ok", "dropped_frames": 0}

    async def exercise_success():
        status = {}
        pause_event = asyncio.Event()
        pause_event.set()
        manager = FakeManager()
        await server_module._run_dataset_preview(
            manager,
            status,
            {
                "dataset": "highD",
                "folder": "data/highD",
                "file": "11",
                "frames": 2,
                "max_fps": 100,
                "ids": "1,2",
                "start_time_ms": "",
            },
            pause_event,
        )
        assert status["status"] == "complete"
        assert status["sent_frames"] == 1
        assert status["dropped_frames"] == 1
        assert len(manager.frames) == 2

    monkeypatch.setattr(preview, "load_levelx_preview_scene", lambda **kwargs: FakeScene())
    asyncio.run(exercise_success())

    async def exercise_error():
        status = {}
        pause_event = asyncio.Event()
        pause_event.set()
        await server_module._run_dataset_preview(
            FakeManager(),
            status,
            {"dataset": "highD", "folder": "data/highD", "file": "11"},
            pause_event,
        )
        assert status["status"] == "error"
        assert "boom" in status["message"]

    monkeypatch.setattr(
        preview,
        "load_levelx_preview_scene",
        lambda **kwargs: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    monkeypatch.setattr(server_module.LOGGER, "exception", lambda *args, **kwargs: None)
    asyncio.run(exercise_error())
