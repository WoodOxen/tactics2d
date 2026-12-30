# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Python-side client for the Tactics2D browser frontend."""

from __future__ import annotations

import http.client
import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from math import cos, isfinite, pi, sin
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable
from urllib import error

if TYPE_CHECKING:
    from tactics2d.scenario import Scenario

try:  # orjson serializes large frames several times faster than json.
    import orjson
except ImportError:  # pragma: no cover - orjson is a core dependency
    orjson = None


def _default_pid_file() -> Path:
    cache_home = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return cache_home / "tactics2d" / "frontend.pid"


def _json_default(value):
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "x") and hasattr(value, "y"):
        return [value.x, value.y]
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, set):
        return list(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable.")


class FrontendRenderer:
    """Send sensor frames to a running Tactics2D frontend server."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8765,
        max_fps: int = 60,
        timeout: float = 1.0,
        wait_ack: bool = True,
        ack_timeout: float = 0.05,
        drop_if_busy: bool = True,
    ):
        self.host = host
        self.port = port
        self.timeout = timeout
        self.max_fps = min(max(1, int(max_fps)), 100)
        self.wait_ack = wait_ack
        self.ack_timeout = ack_timeout
        self.drop_if_busy = drop_if_busy
        self._last_send_time = 0.0
        self._http: http.client.HTTPConnection | None = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def _encode(self, payload: dict[str, Any]) -> bytes:
        if orjson is not None:
            try:
                return orjson.dumps(payload, default=_json_default)
            except TypeError:
                pass  # e.g. integer dict keys; the stdlib encoder coerces them
        return json.dumps(payload, default=_json_default).encode("utf-8")

    def _reset_connection(self) -> None:
        if self._http is not None:
            try:
                self._http.close()
            except Exception:
                pass
        self._http = None

    def _request(self, method: str, path: str, body: bytes | None = None) -> dict[str, Any]:
        # A keep-alive connection is reused across frames; a fresh TCP + HTTP
        # handshake per frame costs tens of milliseconds and caps the rate.
        headers = {"Content-Type": "application/json"} if body is not None else {}
        for attempt in (0, 1):
            if self._http is None:
                self._http = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
            try:
                self._http.request(method, path, body=body, headers=headers)
                response = self._http.getresponse()
                data = response.read()
                status = response.status
            except (http.client.HTTPException, OSError):
                self._reset_connection()
                if attempt:
                    raise
                continue

            if status >= 400:
                raise error.HTTPError(
                    f"{self.base_url}{path}", status, data.decode("utf-8"), {}, None
                )
            return json.loads(data.decode("utf-8"))
        raise RuntimeError("unreachable")

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", path, body=self._encode(payload))

    def _get(self, path: str) -> dict[str, Any]:
        return self._request("GET", path)

    def close(self) -> None:
        """Close the keep-alive connection to the server."""
        self._reset_connection()

    def health(self) -> dict[str, Any]:
        return self._get("/health")

    def wait_until_ready(self, timeout: float = 5.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                self.health()
                return True
            except (OSError, error.URLError):
                time.sleep(0.1)
        return False

    def set_layout(self, layout: str) -> dict[str, Any]:
        return self._post("/api/layout", {"layout": layout})

    def preview_status(self) -> dict[str, Any]:
        return self._get("/api/preview/status")

    def pause_preview(self) -> dict[str, Any]:
        return self._post("/api/preview/pause", {})

    def resume_preview(self) -> dict[str, Any]:
        return self._post("/api/preview/resume", {})

    def stop_preview(self) -> dict[str, Any]:
        return self._post("/api/preview/stop", {})

    def preview_demo(self, max_fps: int | None = None) -> dict[str, Any]:
        payload = {}
        if max_fps is not None:
            payload["max_fps"] = max_fps
        return self._post("/api/preview/demo", payload)

    def preview_map(
        self, osm_path: Path | str, lanelet2: bool = True, map_config: str | None = None
    ) -> dict[str, Any]:
        return self._post(
            "/api/preview/map",
            {"osm_path": osm_path, "lanelet2": lanelet2, "map_config": map_config},
        )

    def preview_dataset(
        self,
        dataset: str,
        folder: Path | str,
        file: str | int,
        osm_path: Path | str | None = None,
        map_config: str | None = None,
        lanelet2: bool = True,
        frames: int = 300,
        start_time_ms: int | None = None,
        ids: Iterable[int] | str | None = None,
        follow_id: int | None = None,
        perception_range: float = 80.0,
        max_fps: int | None = None,
        loop: bool = False,
    ) -> dict[str, Any]:
        payload = {
            "dataset": dataset,
            "folder": folder,
            "file": file,
            "osm_path": osm_path,
            "map_config": map_config,
            "lanelet2": lanelet2,
            "frames": frames,
            "start_time_ms": start_time_ms,
            "ids": ids,
            "follow_id": follow_id,
            "perception_range": perception_range,
            "max_fps": self.max_fps if max_fps is None else max_fps,
            "loop": loop,
        }
        return self._post("/api/preview/dataset", payload)

    @staticmethod
    def iter_scenario_frames(
        scenario: Scenario,
        *,
        frame: int | None = None,
        overview_range: float | None = None,
        follow_range: float = 24,
        lookahead: float = 10,
    ) -> Iterator[dict[str, Any]]:
        """Yield synchronized overview and ego-following frames without opening a connection.

        The input needs a map and an ego with a heading at each requested frame.
        Pass a zero-based frame index to seek, or omit it to play the full scenario.
        The overview fits the ego path unless a range in metres is supplied, in which
        case it tracks the ego with north up. The follow view is centred `lookahead`
        metres ahead and spans `follow_range` metres either side of the centre.
        Each record contains `frame_id`, elapsed seconds in `time` and a `payload`
        for `send_frame`. The first record includes the map even on a seek.
        Invalid frame indices, camera parameters or missing ego poses raise ValueError.
        """
        import numpy as np

        from .preview import _sensor_payload
        from .recording import _RecordingCamera

        ego = scenario.ego
        if ego is None or scenario.map_ is None:
            raise ValueError("A browser recording requires a map and an ego participant")
        times = scenario.frames
        if frame is not None and (type(frame) is not int or not 0 <= frame < len(times)):
            raise ValueError(f"Choose a frame from 0 to {len(times) - 1}")
        if not isfinite(lookahead) or not isfinite(follow_range) or follow_range <= 0:
            raise ValueError("Expected finite lookahead and a positive follow range")
        if overview_range is None:
            path = np.array([s.location for s in ego.trajectory.history_states.values()])
            if not len(path):
                raise ValueError("Missing ego trajectory")
            center = ((path.min(axis=0) + path.max(axis=0)) / 2).tolist()
            span = max(36, float(np.ptp(path, axis=0).max()) / 2 + 15)
        elif not isfinite(overview_range) or overview_range <= 0:
            raise ValueError("Expected a positive overview range")
        camera = _RecordingCamera(scenario)
        for i in range(len(times)) if frame is None else (frame,):
            stamp = times[i]
            state = ego.get_state(stamp) if ego.is_active(stamp) else None
            if state is None or state.heading is None:
                raise ValueError(f"Missing ego pose at {stamp} ms")
            x, y = state.location
            yaw = state.heading
            if overview_range is not None:
                center, span = (x, y), overview_range
            ahead = x + lookahead * cos(yaw), y + lookahead * sin(yaw)
            geometry = camera._geometry(stamp)
            sensors = [
                _sensor_payload(f"{scenario.id_}-overview", i, center, 0, span, geometry, 0.9),
                _sensor_payload(
                    f"{scenario.id_}-follow", i, ahead, yaw - pi / 2, follow_range, geometry, 0.9
                ),
            ]
            if geometry["map_data"] is None:
                for sensor in sensors:
                    del sensor["map_data"]
            payload = {"frame": i, "sensors": sensors, "remove_missing_sensors": True}
            yield {"frame_id": i, "time": (stamp - times[0]) / 1000, "payload": payload}

    def send_frame(
        self,
        sensors: Iterable[dict[str, Any]],
        frame: int | None = None,
        layout: str | None = None,
        sensor_id_to_remove: Iterable[str] | None = None,
        remove_missing_sensors: bool = True,
        wait_ack: bool | None = None,
        ack_timeout: float | None = None,
        drop_if_busy: bool | None = None,
        *,
        replace_state: bool = False,
    ) -> dict[str, Any]:
        """Publish a delta, or replace all streams with a complete recording snapshot."""
        # Pace against the previous send *start*; anchoring on completion would
        # add the request time to every interval and cap the rate below max_fps.
        min_interval = 1.0 / self.max_fps
        wait = self._last_send_time + min_interval - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        self._last_send_time = time.monotonic()

        payload = {"sensors": list(sensors)}
        if frame is not None:
            payload["frame"] = frame
        if layout is not None:
            payload["layout"] = layout
        if sensor_id_to_remove is not None:
            payload["sensor_id_to_remove"] = list(sensor_id_to_remove)
        if replace_state:
            payload["replace_state"] = True

        payload["remove_missing_sensors"] = remove_missing_sensors
        payload["wait_ack"] = self.wait_ack if wait_ack is None else wait_ack
        payload["ack_timeout"] = self.ack_timeout if ack_timeout is None else ack_timeout
        payload["drop_if_busy"] = self.drop_if_busy if drop_if_busy is None else drop_if_busy

        return self._post("/api/frame", payload)


class FrontendServer:
    """Context manager that owns a background frontend server process."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8765,
        max_fps: int = 60,
        open_browser: bool = False,
        pid_file: Path | None = None,
    ):
        self.host = host
        self.port = port
        self.max_fps = max_fps
        self.open_browser = open_browser
        self.pid_file = pid_file
        self.process = None
        self.renderer = FrontendRenderer(host, port, max_fps=max_fps)

    def __enter__(self) -> FrontendRenderer:
        self.process = start_server_process(
            self.host,
            self.port,
            demo=False,
            max_fps=self.max_fps,
            open_browser=self.open_browser,
            pid_file=self.pid_file,
        )
        if not self.renderer.wait_until_ready(timeout=5.0):
            raise RuntimeError(f"Tactics2D frontend did not start on {self.renderer.base_url}.")

        return self.renderer

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        stop_server_process(self.pid_file)


def start_server_process(
    host: str = "127.0.0.1",
    port: int = 8765,
    demo: bool = False,
    max_fps: int = 30,
    open_browser: bool = False,
    pid_file: Path | None = None,
) -> subprocess.Popen:
    """Start the frontend server in a background process and write its PID."""

    command = [
        sys.executable,
        "-m",
        "tactics2d.display.renderers.web.server",
        "--host",
        host,
        "--port",
        str(port),
        "--max-fps",
        str(max_fps),
    ]
    if demo:
        command.append("--demo")
    if open_browser:
        command.append("--open")

    process = subprocess.Popen(
        command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True
    )
    pid_file = pid_file or _default_pid_file()
    pid_file.parent.mkdir(parents=True, exist_ok=True)
    pid_file.write_text(str(process.pid), encoding="utf-8")
    return process


def stop_server_process(pid_file: Path | None = None) -> int:
    """Stop a background frontend server process and return the stopped PID."""

    pid_file = pid_file or _default_pid_file()
    if not pid_file.exists():
        raise FileNotFoundError(f"No frontend PID file found at {pid_file}.")

    pid = int(pid_file.read_text(encoding="utf-8").strip())
    os.kill(pid, signal.SIGTERM)
    pid_file.unlink(missing_ok=True)
    return pid
