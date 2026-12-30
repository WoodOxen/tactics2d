<div class="page-path">Python API <span>/</span> tactics2d.dataset_parser</div>

# Dataset parsers {#dataset-parsers}

Read recorded trajectories and maps, then [match participants to lanes](routing.md#recorded-routes).

[Supported datasets](../dataset_support/index.md) · [Visualize a recording](../tutorial/dataset_visualization.ipynb)

## Build scenarios from parser output

`parse_trajectory()` returns a [`TrajectoryParseResult`](#tactics2d.dataset_parser.TrajectoryParseResult). Read `result.participants` and
`result.time_range`, or unpack `people, times = result` and pass them to
[`ScenarioBuilder(people, map_, times)`](scenario.md). Dictionary keys match participant IDs.
The range includes the first and last selected timestamps in milliseconds. An empty window
returns `({}, (inf, -inf))`. Check for an empty selection before building a scenario.

Parsers that support time filtering accept `time_range=(start_ms, end_ms)` with both
endpoints included. Argoverse 2 and WOMD read whole scenarios. WOMD accepts a `scenario_id`
and either a `dataset` iterator or the `file` and `folder` arguments.

- DLP uses the original token for the key, participant and trajectory. Static obstacles carry
  the recording lifetime, so later windows can still include them. After parsing, `parser.frame_ids`
  lists the selected timestamps in milliseconds, including frames with no moving agents.
  Reuse one `DLPParser` for several windows. The first nonempty request indexes the
  recording, which costs time and memory even for a short window. A different recording
  or a change to the frame or instance files invalidates the index. Each call creates
  independent participants and states.
- NGSIM uses integer IDs. Time filters and returned bounds use `Frame_ID * 100` milliseconds.
  Pass integers or their decimal strings to `ids`. The parser rejects fractional IDs.
- For WOMD and nuPlan, a reconstructed boundary can lack a source road line. The lane retains
  these references in `custom_tags["missing_line_ids"]`. Missing nuPlan speed limits are `None`.
- Participant filters match a parser's `type_` label or its lowercase class name. For example,
  Argoverse 2 preserves `bus` and `motorcycle` for vehicles and cyclists respectively.
  A parser that only supplies the broad class cannot recover the original subtype.
- Each dataset supplies its own participant classes, type labels and default dimensions
  in metres. Argoverse 2 and nuPlan keep unknown labels on `Other`. DriveInsightD
  treats an unrecognized vehicle category as a car. LevelX and DLP require a known label.
- DriveInsightD reads the available length, width and height from the vehicle or
  pedestrian's `Dimensions` element. For cyclists and pedestrians, WOMD averages
  each dimension over valid observations where that measurement is finite and positive.
  Missing values use the [participant defaults](participant.md#templates-for-traffic-participants).

## CitySim clocks and maps

Use `CitySimParser()` for raw 30 Hz frame numbers, `CitySimParser(fps=10)` for
renumbered 10 Hz files or `CitySimParser(target_fps=10)` to keep multiples of
three from raw data. Windows include both endpoints in absolute milliseconds.
Gaps remain gaps and duplicate vehicle timestamps raise an error. Local tracks
use the original axes in metres, course in radians and speed in m/s.

Map mode requires vehicle center longitude and latitude, a metric horizontal
OpenDRIVE projection and a site calibration. Save the following example as
`citysim.json` beside the CSV. Replace the illustrative values with measured ones.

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

Map yaw is counterclockwise from positive X, computed as `course_axis_deg - course`
and converted to radians. The fixed XY translation `offset_m` is applied after
projection. Calibrate each site separately. A missing GPS pair `(-1, -1)` raises
by default. Set `"skip_missing_gps": true` to warn and omit those samples.
Omit map options for recordings without GPS.

## CitySim quality catalog

Use a trusted, unpacked CitySim 4.0 or 5.0 resource pack with the original CSVs
bound by its CLI. The manifest is checked for data integrity. The default
selection excludes flagged targets and neighbours. The 5.0 local graphs use
image coordinates in metres with positive Y downwards. See the
[worked example](../dataset_support/citysim_catalog.ipynb).

```python
from tactics2d.dataset_parser import CitySimCatalog

catalog = CitySimCatalog("CitySim-5.0")
starts = catalog.windows("RoundaboutB-03.csv")
agents, targets, road = catalog.load_window("RoundaboutB-03.csv", starts[0])
```

Build a catalog from your own CSV and calibration with
`python tools/citysim/build_catalog.py site/recording.csv site/citysim.json out`.
Supply the original CSV via `source="site/recording.csv"` when loading a window.
See `tools/citysim/README.md` for screening limits and version-specific map repairs.

## nuScenes

Use [parse_trajectory](#tactics2d.dataset_parser.NuScenesParser.parse_trajectory) for measured poses.
For offline replay, [parse_scenes](#tactics2d.dataset_parser.NuScenesParser.parse_scenes) reads the tables once for a batch.
Keep the next keyframe when filtering by time. [to_scenario](#tactics2d.dataset_parser.NuScenesRecording.to_scenario)
can use it to interpolate the last frame and estimate velocity.

<!-- --8<-- [start:nuscenes] -->
```python
from tactics2d.dataset_parser import NuScenesParser
from tactics2d.map.parser import NuScenesMapParser

parser = NuScenesParser()
root = "data/nuScenes"
record = parser.parse_scenes([685], root)["scene-0685"]
scene = record.to_scenario(
    7, fps=25, frame_count=126, max_ego_gap_us=125_000, max_annotation_gap_us=750_000
)
scene.map_ = NuScenesMapParser().parse(record.location, root)
scene.save("window.tactics")
```
<!-- --8<-- [end:nuscenes] -->

## LevelX maps

Pass `map_config` from [LevelX recording metadata](#tactics2d.dataset_parser.LevelXParser.parse_recording)
to [OSMParser](map.md#tactics2d.map.parser.OSMParser) with `lanelet2=True`.

::: tactics2d.dataset_parser
    options: {toc_label: Dataset parser API}
