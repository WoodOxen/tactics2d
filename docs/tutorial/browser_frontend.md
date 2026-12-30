# Browser Frontend

## Start the Frontend

Run `tactics2d start` to open the live view at `http://127.0.0.1:8765`.
Use `tactics2d start --background --no-open` for a background server without a
browser. Check it with `tactics2d status` and stop it with `tactics2d stop`.

### Remote mode

The server has no authentication. Keep the default loopback binding on the
simulation machine, run `ssh -L 8765:127.0.0.1:8765 user@server` on your
workstation and open the local URL above. On a trusted network, `start` and
`preview` accept `--host` and `--port`. Pass the server address to
`FrontendRenderer(host=..., port=...)`.

## Preview a Demo, Map, or Dataset

`tactics2d preview demo` starts the server if needed. Use
`tactics2d preview map path/to/map.osm` for Lanelet2 or add `--plain-osm` for plain OSM.

To follow a vehicle in a LevelX recording, use its integer ID. If the matching
map cannot be located, pass `--osm path/to/map.osm`.

<!-- --8<-- [start:levelx] -->
```bash
tactics2d preview dataset --dataset highD --folder /path/to/highD/data \
  --file 11 --follow-id 44
```
<!-- --8<-- [end:levelx] -->

For a NuPlan log, the preview looks up the city map in the local `maps/` directory.

<!-- --8<-- [start:nuplan] -->
```bash
tactics2d preview dataset --dataset NuPlan --folder /path/to/nuPlan/data/cache \
  --file mini/2021.10.05.07.10.04_veh-52_01442_01802.db
```
<!-- --8<-- [end:nuplan] -->

## Dataset Discovery

`tactics2d start --data-root /mnt/datasets` sets the search root for the server.
Alternatively, set `TACTICS2D_DATA_ROOT` to one or more paths separated by
`os.pathsep`. The server also checks `./data`. Use the dropdowns to select a
recording, or enter paths under **更多**. Run `tactics2d preview dataset --help`
for the available preview sources and flags.

| Dataset | Example path under the root | Map |
|---|---|---|
| LevelX | `highD/data/11_tracks.csv` | Registered OSM configuration |
| NuPlan | `nuPlan/data/cache/<split>/*.db` | GeoPackage city map |
| NGSIM | `NGSIM/<location>/trajectories*.csv` | `gis-files/*.shp` beside the CSV |
| INTERACTION | `INTERACTION/recorded_trackfiles/<scenario>/vehicle_tracks_000.csv` | `INTERACTION/maps/<scenario>.osm` |
| DLP | `DLP/data/DJI_0001_frames.json` | `DLP.osm` in or above the data directory |
| CitySim | `CitySim/<location>/*.csv` | Optional OpenDRIVE map named in the adjacent `citysim.json` |
| Argoverse 2 | `Argoverse2/<split>/<scenario>/*.parquet` | `log_map_archive_*.json` beside the Parquet file |
| DriveInsightD | `DriveInsightD/<id>_scenario.xosc` | Optional `.xodr` in the same directory |
| WOMD | `WOMD/<split>/*.tfrecord*` | Embedded per scenario |

For WOMD shards up to 32 MiB, the dropdown lists at most 50 scenarios per shard.
Larger shards open on the first scenario. Use `--file "<shard>/<scenario_id>"`
to select a scenario directly.

## CitySim configuration {#citysim}

The preview starts at the first valid timestamp. Keep one site and source clock
per directory. Without `citysim.json`, the preview assumes a 30 Hz recording.
If you add this file beside the CSV, specify the source rate in `fps`.
Use `{"fps": 30, "target_fps": 10}` to keep raw frames divisible by three,
or `{"fps": 10}` for files already renumbered at 10 Hz.

Map mode requires vehicle center longitude and latitude, a metric horizontal
OpenDRIVE projection and a site calibration. Save the following example as
`citysim.json` beside the CSV. Replace the illustrative values with measured ones.

<!-- --8<-- [start:citysim-map] -->
```json
{"fps": 30, "target_fps": 10, "xodr_file": "site.xodr", "course_axis_deg": 90, "offset_m": [0, 0]}
```

```python
from tactics2d.dataset_parser import CitySimParser
from tactics2d.map.parser import XODRParser

parser = CitySimParser.from_config("site/citysim.json")
road_map = XODRParser().parse(str(parser.xodr_file))
agents, interval = parser.parse_trajectory("recording.csv", "site", time_range=(0, 3900))
```
<!-- --8<-- [end:citysim-map] -->

Map yaw is counterclockwise from positive X, computed as `course_axis_deg - course`
and converted to radians. The fixed XY translation `offset_m` is applied after
projection. Calibrate each site separately. A missing GPS pair `(-1, -1)` raises
by default. Set `"skip_missing_gps": true` to warn and omit those samples.
Omit map options for recordings without GPS.

### CitySim quality catalog

Use a trusted, unpacked CitySim 4.0 or 5.0 resource pack with the original CSVs
bound by its CLI. The manifest is checked for data integrity. The default
selection excludes flagged targets and neighbours. The 5.0 local graphs use
image coordinates in metres with positive Y downwards. See the
[worked example](../dataset_support/citysim_catalog.ipynb).

<!-- --8<-- [start:citysim-catalog] -->
```python
from tactics2d.dataset_parser import CitySimCatalog

catalog = CitySimCatalog("CitySim-5.0")
starts = catalog.windows("RoundaboutB-03.csv")
agents, targets, road = catalog.load_window("RoundaboutB-03.csv", starts[0])
```
<!-- --8<-- [end:citysim-catalog] -->

Build a catalog from your own CSV and calibration with
`python tools/citysim/build_catalog.py site/recording.csv site/citysim.json out`.
Supply the original CSV via `source="site/recording.csv"` when loading a window.
See `tools/citysim/README.md` for screening limits and version-specific map repairs.

## Send Live Frames from Python

With `tactics2d start` running, send sensor data through
[FrontendRenderer](../api/display.md#tactics2d.display.renderers.web.FrontendRenderer).
For a custom simulation, use the map and participant data from `BEVCamera.update`.

<!-- --8<-- [start:live] -->
```python
from contextlib import closing

from tactics2d.display.renderers.web import FrontendRenderer


def stream(renderer):
    car = {
        "id": 1, "type": "vehicle", "shape": "polygon", "color": "vehicle",
        "geometry": [[-2, -1], [2, -1], [2, 1], [-2, 1]], "rotation": 0.0,
    }
    sensor = {
        "id": "road", "perception_range": 30, "position": [0, 0], "yaw": 0.0,
        "participant_data": {"participants": [car]},
    }
    for frame in range(120):
        car["position"] = [frame * 0.2 - 12, 0]
        renderer.send_frame([sensor], frame=frame)


with closing(FrontendRenderer(max_fps=30)) as renderer:
    stream(renderer)
```
<!-- --8<-- [end:live] -->

For a script that starts and stops its own server, use
[FrontendServer](../api/display.md#tactics2d.display.renderers.web.FrontendServer) with the same
`stream` function. Give this server its own port and PID file.

<!-- --8<-- [start:renderer] -->
```python
from pathlib import Path

from tactics2d.display.renderers.web import FrontendServer

with FrontendServer(port=9001, pid_file=Path("preview-9001.pid"), open_browser=True) as renderer:
    stream(renderer)
```
<!-- --8<-- [end:renderer] -->

### Replay a native scenario

Use [FrontendRenderer.iter_scenario_frames](../api/display.md#tactics2d.display.renderers.web.FrontendRenderer.iter_scenario_frames)
to send synchronized overview and follow views to an existing server.
The file needs a map and an ego track with headings.

<!-- --8<-- [start:replay] -->
```python
from contextlib import closing

from tactics2d.display.renderers.web import FrontendRenderer
from tactics2d.scenario import Scenario

sample = Scenario.load("clip.tactics")
with closing(FrontendRenderer(max_fps=sample.fps)) as renderer:
    for row in FrontendRenderer.iter_scenario_frames(sample):
        renderer.send_frame(**row["payload"], drop_if_busy=False)
```
<!-- --8<-- [end:replay] -->

Write each row as one JSON line to save the same stream for server replay.

### Multiple environments on one server

Start the server separately. Give each publisher a distinct sensor ID and pass
`remove_missing_sensors=False` to `send_frame`. With the snapshot API, use
`BrowserBackend(sensor_id="env-a", exclusive=False)` so closing one view leaves
the others visible.

## Recording

### Screen recording (browser)

**录屏** captures the visible tiles at the browser's rendering speed. **兼容模式**
uploads the capture to the server for conversion to H.264 MP4 with FFmpeg.
Disable it for a direct download. The browser also falls back to the original
capture if conversion is unavailable.

### Frame recording and replay (server)

**帧录制** saves the current snapshot and subsequent frame payloads as JSONL
before checking if the browser is busy. Select a saved recording to replay it.
Recordings and dataset previews share pause, resume and stop controls.

The progress bar counts processed frames in the current pass, including frames
dropped when the browser is busy. The sent count excludes drops and accumulates
across loops.

Both sources use `max_fps` (default 30, clamped to 1–100). The frame interval
includes sensor preparation and waiting for the browser to acknowledge the frame.
Pausing during preparation keeps that frame for resume. An empty dataset preview
finishes immediately, even when looping.

Set `TACTICS2D_RECORD_DIR` to change the recording directory. The default is
`tactics2d/recordings` under `XDG_CACHE_HOME` or `~/.cache`.

| HTTP request | Body |
|---|---|
| `POST /api/record/start` | Optional `{"name": "drive"}` |
| `POST /api/record/stop` | — |
| `GET /api/recordings` | — |
| `POST /api/preview/replay` | `{"name": "drive", "max_fps": 30, "loop": false}` |

### Offline rendering (Python)

For PNG or GIF files, send the same snapshots to a backend that returns pixels,
such as Matplotlib. See [Recording output](#recording-output).

## Practical Notes

- Live view restores the latest snapshot on refresh. Use a recording for replay.
- If only vehicles appear, check that the source map contains geometry. Lane IDs alone cannot supply road outlines.
- With `--follow-id`, the camera uses the first pose before the track starts, then holds the last observed pose during gaps and after the track ends. Participants appear only at observed times.

### Frame rates up to 100 Hz

`max_fps` limits publishing to 1–100 Hz. By default, `FrontendRenderer` waits
for a browser acknowledgement or timeout and can drop frames while busy.
Set `wait_ack=False` to publish without waiting, or `drop_if_busy=False` to
disable the server's busy check. The browser applies updates in order and can
draw several updates in one refresh. If the server skips delivery, it keeps
applying changes and sends a complete snapshot when the browser acknowledges
the previous frame or the next frame is sent. This also covers the final frame.
When replaying a recording with `send_frame(**row["payload"])`, a snapshot
marked `replace_state=True` replaces all sensor streams, including their map objects.

## Unified Display Backend

Tactics2D provides a unified `DisplayBackend` interface that wraps all rendering
modes (pygame, browser, matplotlib, null) behind a single API. This is the
recommended way to render scenes in new code.

### Using the Factory

For [SceneSnapshot](../api/display.md#tactics2d.display.SceneSnapshot) data, call
`reset` to connect to a server or start one. Passing the first snapshot to
`reset` displays it immediately. Use `render` for subsequent snapshots.

<!-- --8<-- [start:backend] -->
```python
from contextlib import closing

from tactics2d.display import CameraMetadata, ParticipantElement, SceneSnapshot, create_display_backend

car = ParticipantElement(
    id_=1, shape="polygon", geometry=[(-2, -1), (2, -1), (2, 1), (-2, 1)],
    position=(0, 0), rotation=0.0, type_="vehicle",
)
camera = CameraMetadata(id_="road", position=(0, 0), yaw=0.0, perception_range=30)
snapshot = SceneSnapshot(participants={1: car}, participant_ids_to_create=[1], cameras=[camera])
with closing(create_display_backend("browser")) as backend:
    backend.reset(snapshot)
```
<!-- --8<-- [end:backend] -->

### Integration with Environments

Use `ParkingEnv(render_mode="browser")` or `RacingEnv(render_mode="browser")`.
Call `env.reset()`, then `env.render()` after each step and `env.close()` when
finished. A server started separately stays available.

### Recording Output

The following example saves the snapshot above using
[FrameExporter](../api/display.md#tactics2d.display.FrameExporter) and Pillow.
Closing the recorder writes pending frames.

<!-- --8<-- [start:export] -->
```python
from tactics2d.display import FrameExporter

with closing(FrameExporter(create_display_backend("matplotlib"), "frames")) as recorder:
    recorder.reset()
    recorder.render(snapshot)
```
<!-- --8<-- [end:export] -->

For GIF output, install `imageio` and use
[GifRecorder](../api/display.md#tactics2d.display.GifRecorder) with an output
filename and `fps`.
