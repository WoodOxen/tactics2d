<div class="page-path">Python API <span>/</span> tactics2d.scenario</div>

# Standalone scenarios

Parse each recording once and export independent files offline. Each file contains native
participants, trajectories, annotations and an optional map. Reading a file needs no source data.

## Build and read one window

Pass `people, times` from the [parser](dataset_parser.md) to [ScenarioBuilder](#tactics2d.scenario.ScenarioBuilder).
Use `None` for a missing map. For a map without traffic, construct a [Scenario](#tactics2d.scenario.Scenario) directly.

<!-- --8<-- [start:window] -->
```python
from tactics2d.scenario import Scenario, ScenarioBuilder, validate_manifests

builder = ScenarioBuilder(people, map_, times)
scene = builder.build(start_time_ms=times[0], duration_s=4, fps=10)
scene.save("example.tactics")
sample = Scenario.load("example.tactics")
```
<!-- --8<-- [end:window] -->

The [export tutorial](../tutorial/scenario_export.md) covers batches, `export_config`,
annotations and replay.

## Timing and batches

Both `time_range` values use absolute milliseconds. Consider a 4 s window at 10 Hz.

- `ScenarioBuilder(..., time_range=(0, 3900))` includes both endpoints of the recording.
- `scene.time_range` is `(0, 4000)`. The last sample is at 3900 ms. The next window starts at 4000 ms.

When rebuilding from `scene.participants`, omit `time_range` to infer the observed bounds.
To preserve the grid bounds even with missing observations, pass
`time_range=(scene.frames[0], scene.frames[-1])`. Passing `scene.time_range` directly
would count the exclusive stop as another available timestamp.

Choose a duration containing a whole number of periods. Each offset is rounded down
independently. Both `windows` and `export` default to a stride of one window, reject shorter
strides and stop when the last grid point would exceed the last input time.

Use `scene.frames` for the grid and `actor.trajectory.frames` for available states.
[Trajectory sampling](participant.md) interpolates only within the window, by default up
to one source period rounded up in ms. Unknown rates default to exact matches only.
Set `max_gap_ms=0` to disable interpolation. Per-frame dimensions and confidence survive
on exact observations only. When speed was not measured, it is derived from interpolated
velocity components. See `interpolated_frames` for derived timestamps.

Each recording needs a stable unique `recording_id` and time origin. A single `build` is
stateless. Use `validate_manifests(path_a, path_b)` to check for overlapping intervals by
recording. Export to a new or empty directory. Missing required actors, empty samples or
unsupported cuts abort the batch. Partial files may remain. Only a successful export
publishes the time-ordered `manifest.csv`.

## Participants and maps

IDs retain their types, including `0`, `"0"` and `"001"`. Ego, targets, group members and
`include_ids` must be present in every window and cannot be excluded. Fixed targets and
group members can be iterators, consumed once per batch. For per-window targets use
`target_selector(actors)`, which receives isolated window-local actors before filtering.

`ParticipantFilter.types` matches parser labels or lowercase class names. Spatial tests
use participant centers at any available frame, all available frames or one absolute
`reference_time_ms`. Selected actors retain their full in-window tracks.
The duration used for `min_duration_s` is the number of available states, including
interpolated states, divided by `fps`.

Pass the filter to `ScenarioBuilder` for independent window copies. To filter an
already sampled window directly, call `ParticipantFilter.select` on its participants.

<!-- --8<-- [start:select] -->
```python
from tactics2d.scenario import ParticipantFilter

policy = ParticipantFilter(types=("vehicle",))
selected = policy.select(scene.participants, region=None, required=set(), fps=scene.fps)
```
<!-- --8<-- [end:select] -->

Use a polygon or multipolygon for `region`, or `None` to skip spatial filtering.
Pass mandatory IDs as a set (`set()` for none) and the window's positive sampling
rate in Hz. The new dictionary and `custom_filter` share the input participants.
Treat these objects as read-only.
Positions use metres and headings use radians. Keep callbacks thread-safe during export.

[MapFilter](map.md#tactics2d.map.extraction.MapFilter) follows the [map extraction rules](map.md). The default `select` keeps whole
features. Use `clip` for simple contiguous cuts. Windows share the source index and restrict
signal states to the window and recording bounds. Removed lane relations appear in
`external_links`. Call [`validate()`](#tactics2d.scenario.Scenario.validate) for gaps, map bounds and topology diagnostics.

## File formats

Both formats use `tactics2d.scenario/1`. The optional `map_boundary` field stores
`(min_x, max_x, min_y, max_y)` in metres. Readers derive bounds from geometry for older
samples. The native `.tactics` file uses gzip JSON and WKB geometry. PyTorch files load
on CPU with `weights_only=True`. Arbitrary Python objects, map extensions and model
runtime state need separate adapters.

NumPy arrays in metadata retain their full shape, including empty axes. Use boolean,
integer, Unicode or 16-, 32- and 64-bit floating-point arrays. Both formats report
the field name for object arrays, extended precision floats and non-finite numbers.

::: tactics2d.scenario
    options: {toc_label: Scenario API}
