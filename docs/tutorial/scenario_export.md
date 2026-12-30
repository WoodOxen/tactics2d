# Export standalone scenarios

## Export a recording

This example uses Argoverse 2, where the ego ID is `"AV"`. Get `people, times` and `map_`
from the [parser](../api/dataset_parser.md#tactics2d.dataset_parser.Argoverse2Parser).
Keep the recording ID and time origin stable across batches. Use a new or empty output directory.

<!-- --8<-- [start:export] -->
```python
from tactics2d.map.extraction import MapFilter
from tactics2d.scenario import (
    ParticipantFilter, Region, Scenario, ScenarioBuilder, validate_manifests,
)

builder = ScenarioBuilder(people, map_, times, recording_id="av2/recording-01")
manifest = builder.export(
    "samples", duration_s=4, fps=10, format="tactics", workers=2,
    ego_id="AV",
    region=lambda actors: Region.from_trajectory(actors["AV"].trajectory, buffer_m=15),
    participant_filter=ParticipantFilter(buffer_m=5),
    map_filter=MapFilter(buffer_m=10, topology_depth=1),
)
print(validate_manifests(manifest))
```
<!-- --8<-- [end:export] -->

Run the [AV2 example](export_scenario.py) from the project root after installation.
Point `AV2_SCENE` at one directory containing a single trajectory parquet and map JSON.

<!-- --8<-- [start:cli] -->
```bash
python docs/tutorial/export_scenario.py "$AV2_SCENE" samples --workers 2
```
<!-- --8<-- [end:cli] -->

Use `--format pt` for PyTorch. Pass a TacticsNet YAML file (requires PyYAML) or a research
profile JSON with `--config`. The Python API accepts a mapping via [`export_config`](../api/scenario.md#tactics2d.scenario.ScenarioBuilder.export_config).
Research profiles use `sample_rate_hz` and the sum of `history_steps` and `future_steps`.
At 10 Hz, 40 or 80 steps give 4 or 8 seconds.

## Choose participants and map coverage

The example buffers the ego's full path by 15 m. A participant whose center enters
this region plus 5 m at any observation keeps its full in-window track. The map uses
an extra 10 m and one hop of neighboring lanes. The ego is mandatory.

If your prediction task has an observation cutoff, pass the observation interval as
`time_range` to `Region.from_trajectory` and restrict participant and target selection
to the observed history too. Manifest checks cover intervals by recording ID. Renamed
duplicates and upstream leakage require separate checks.

## Read one file

<!-- --8<-- [start:read] -->
```python
import csv

with manifest.open(encoding="utf-8", newline="") as f:
    first = next(csv.DictReader(f))
scene = Scenario.load(manifest.parent / first["file"])
scene.set_ego("AV")
scene.set_targets(["AV"])
scene.add_group("focus", ["AV"])
print(scene.validate())
scene.save("annotated.tactics")
```
<!-- --8<-- [end:read] -->

## Replay the first window

<!-- --8<-- [start:replay] -->
```python
from tactics2d.traffic import ScenarioReplay

replay = ScenarioReplay(scene)
print(replay.frame, list(replay.get_observation()))
states = replay.update()
print(replay.frame, list(states))
```
<!-- --8<-- [end:replay] -->

Continue with [behavior models](../api/behavior.md), [traffic replay](../api/traffic.md)
or [ego tracking](../api/envs.md). See the [scenario API](../api/scenario.md) for constraints.
