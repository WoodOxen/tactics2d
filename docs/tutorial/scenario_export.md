# Export standalone scenarios

## Build and replay one window {#build-a-window}

Set `AV2_SCENE` to an Argoverse 2 (AV2) recording directory containing one trajectory
Parquet file. With Tactics2D installed, run the following block in a fresh working
directory. It saves the first window as `window.tactics`, reloads it and prints the
active participant IDs at every timestamp. This first example needs no map.

For a recording starting at 0 ms, expect 40 lines from 0 to 3900 ms. The
[builder](../api/scenario.md#tactics2d.scenario.ScenarioBuilder) includes both input
endpoints. The saved window spans `[0, 4000)` ms, so the next window starts at 4000 ms.

## Export a recording {#export-a-recording}

For a batch with maps, put the matching map JSON beside the Parquet file.
Run these commands from the repository root with a new or empty `samples` directory.

<!-- --8<-- [start:cli] -->
```bash
python docs/tutorial/scenario_export.py "$AV2_SCENE" samples --workers 2
python docs/tutorial/scenario_replay.py
```
<!-- --8<-- [end:cli] -->

The [export script](scenario_export.py) prints the number of windows and the first
sample's time range. The [replay script](scenario_replay.py) reads `samples/manifest.csv`
and plays the first window. The functions below show how to customize this workflow.

## Parse a recording {#parse-a-recording}

Pass both paths to the [AV2 parser](../api/dataset_parser.md#tactics2d.dataset_parser.Argoverse2Parser).
Keep the recording ID and time origin stable across batches so
[manifest validation](../api/scenario.md#tactics2d.scenario.validate_manifests) can detect overlap.

For [other parsers](../api/dataset_parser.md), check for an empty selection and review
[participant defaults](../api/participant.md#templates-for-traffic-participants) if dimensions
are missing. For LevelX, pass `map_config` from the [recording metadata](../api/dataset_parser.md#tactics2d.dataset_parser.LevelXParser.parse_recording)
to the [Lanelet2 map parser](../api/map.md#tactics2d.map.parser.OSMParser).

## Choose participants and map coverage {#choose-participants-and-map-coverage}

Use [ParticipantFilter.select](../api/scenario.md#tactics2d.scenario.ParticipantFilter.select)
to inspect vehicles in a loaded sample. Treat selected participants as read-only.

## Customize batch export {#export-windows}

The batch requires the AV2 ego vehicle (`AV`) in every window. It keeps full tracks
for participants whose centers enter the buffered region around the ego path and adds
nearby lanes with [MapFilter](../api/map.md#tactics2d.map.extraction.MapFilter).

For prediction, using the full ego path can leak future information. Limit
[Region.from_trajectory](../api/scenario.md#tactics2d.scenario.Region.from_trajectory)
to the observation interval and select participants and targets using only that history.

Use `--format pt` for PyTorch. Pass a TacticsNet YAML file (requires PyYAML) or a research
profile JSON with `--config` to [configure the timing](../api/scenario.md#tactics2d.scenario.ScenarioBuilder.export_config).
A successful batch publishes `manifest.csv`. After a failure, check for partial files
and retry in an empty directory.

## Screen windows and read batches {#screen-windows}

For a separate export, pass the AV2 builder and a new output directory to
`screen_windows`. The example requires observed ego states on at least 90% of
the grid and 20 consecutive frames. Choose [thresholds](../api/scenario.md#tactics2d.scenario.QualityRules)
for your task. Inspect `screening.jsonl` for rejected windows. The
[catalog](../api/scenario.md#tactics2d.scenario.ScenarioCatalog) reads accepted
windows in order and can package a subset with `pack()`.

## Read one file {#read-one-file}

Read the first path from the manifest to preserve source order even with multiple workers.

## Annotate a sample {#annotate}

To mark the AV2 ego as a prediction target, pass the loaded scene and a new filename
to `annotate`. This updates the scene in memory and saves the annotated copy.

## Replay the first window {#replay-the-first-window}

[ScenarioReplay](../api/traffic.md#tactics2d.traffic.ScenarioReplay) starts on the first frame.
Read the initial observation before advancing. A single-frame sample is already complete at
that point. The replay script uses this iterator to yield each timestamp and its states.

## nuScenes {#nuscenes}

For measured poses, use [parse_trajectory](../api/dataset_parser.md#tactics2d.dataset_parser.NuScenesParser.parse_trajectory).
For offline replay, pass the dataset root and a new `.tactics` path to `nuscenes_window`.
Its defaults use the trainval split. When filtering by time, retain the next keyframe
so [to_scenario](../api/dataset_parser.md#tactics2d.dataset_parser.NuScenesRecording.to_scenario)
can interpolate the final frame and estimate velocity. Pass the resulting scene to
`replay` for offline playback.

## Next steps {#next-steps}

Use [inspect_html](../api/scenario.md#tactics2d.scenario.Scenario.inspect_html) to review
a sample offline. The report embeds trajectory data. The [highD benchmark](benchmark_scenario.py)
takes the parent of `trajectory_sample` and `map`. The optional [SUMO example](replay_scenario.py)
requires TraCI and explicit bindings to a matching network. Use complete single-lane
tracks with a constant integer step in milliseconds.

Continue with [browser replay](browser_frontend.md#replay-a-native-scenario),
[ego tracking with ScenarioEnv](../api/envs.md#tactics2d.envs.ScenarioEnv) or
[behavior models](../api/behavior.md).
