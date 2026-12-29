<div class="page-path">Python API <span>/</span> tactics2d.dataset_parser</div>

# Dataset parsers {#dataset-parsers}

Read recorded trajectories and maps, then [match participants to lanes](routing.md#recorded-routes).

[Supported datasets](../dataset_support/index.md) · [Visualize a recording](../tutorial/dataset_visualization.ipynb)

## Build scenarios from parser output

Unpack the [parser result](#tactics2d.dataset_parser.TrajectoryParseResult) as `people, times`.
Check that `people` is nonempty before calling [ScenarioBuilder](scenario.md).
Input and output bounds are inclusive milliseconds. Argoverse 2 and WOMD read whole scenarios.

- Reuse a [DLP parser](#tactics2d.dataset_parser.DLPParser) across windows. The first nonempty request indexes the recording. Each call creates independent states. Check `frame_ids` for frames without moving agents.
- [NGSIM](#tactics2d.dataset_parser.NGSIMParser.parse_trajectory) uses integer IDs and `Frame_ID * 100` milliseconds.
- WOMD and nuPlan preserve missing road line references in `custom_tags["missing_line_ids"]`. Missing nuPlan speed limits are `None`.
- Filters match the parser label or lowercase class name. Argoverse 2 and nuPlan retain unknown labels on `Other`. DriveInsightD treats unknown vehicles as cars. LevelX and DLP require known labels.
- DriveInsightD reads `Dimensions`. WOMD averages each valid, positive dimension for cyclists and pedestrians. See [participant defaults](participant.md#templates-for-traffic-participants) for missing values.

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
