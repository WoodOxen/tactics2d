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
