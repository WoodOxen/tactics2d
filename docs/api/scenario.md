<div class="page-path">Python API <span>/</span> tactics2d.scenario</div>

# Standalone scenarios

Parse each recording once and export independent files offline. Each file contains native
participants, trajectories, annotations and an optional map. Reading a file needs no source data.

## Build and read one window

Use the participant dictionary and inclusive time range from the [parser](dataset_parser.md)
as `people, times`. Pass `None` for a missing map. This Argoverse 2 example uses ego ID `"AV"`.

```python
from tactics2d.scenario import Scenario, ScenarioBuilder, validate_manifests

builder = ScenarioBuilder(people, map_, times, recording_id="av2/recording-01")
scene = builder.build(start_time_ms=times[0], duration_s=4, fps=10, ego_id="AV")
scene.save("example.tactics")
sample = Scenario.load("example.tactics")
```

The [export tutorial](../tutorial/scenario_export.md) covers batches, `export_config` and annotations.

## Timing and batches

Input times include the first and last observations in milliseconds. Output windows are
half-open. At 10 Hz the first 4 s window starting at zero samples 0 through 3900 ms.
The next starts at 4000 ms. Choose a whole number of periods. Each offset is rounded down
independently. Both `windows` and `export` default to a stride of one window, reject shorter
strides and stop when the last grid point would exceed the last input time.

Use `scene.frames` for the grid and `actor.trajectory.frames` for actual observations.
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

`ParticipantFilter.matches_type(actor)` checks only the parser label or lowercase class
name against `types`. It returns `True` when `types` is unset.
`ParticipantFilter.select` tests centers at any observation, all observations or a specified
absolute time in ms. Selected actors retain their full in-window tracks. Positions use
metres and headings use radians. Keep callbacks thread-safe and source data unchanged.

`MapFilter` follows the [map extraction rules](map.md). The default `select` keeps whole
features. Use `clip` for simple contiguous cuts. Windows share the source index and restrict
signal states to the window and recording bounds. Removed lane relations appear in
`external_links`. Call `validate()` for gaps, map bounds and topology diagnostics.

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
