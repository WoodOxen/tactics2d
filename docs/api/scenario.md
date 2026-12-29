<div class="page-path">Python API <span>/</span> tactics2d.scenario</div>

# Standalone scenarios

Parse each recording once and export independent files offline. Each file contains native
participants, trajectories, annotations and an optional map. Reading a file needs no source data.

## Build and read one window

Pass `people, times` from the [parser](dataset_parser.md) to [ScenarioBuilder](#tactics2d.scenario.ScenarioBuilder).
Use `None` for a missing map. For a map without traffic, construct a [Scenario](#tactics2d.scenario.Scenario) directly.

<!-- --8<-- [start:window] -->
```python
from tactics2d.scenario import Scenario, ScenarioBuilder

builder = ScenarioBuilder(people, map_, times)
scene = builder.build(start_time_ms=times[0], duration_s=4, fps=10)
scene.save("example.tactics")
sample = Scenario.load("example.tactics")
```
<!-- --8<-- [end:window] -->

The [export tutorial](../tutorial/scenario_export.md) covers batches, annotations and replay.

## Timing and batches

At 10 Hz, input bounds `(0, 3900)` include the last observation at 3900 ms.
The 4 s output window is `(0, 4000)`, excluding 4000 ms. To rebuild with the same grid
even when observations are missing, pass `(scene.frames[0], scene.frames[-1])` to the builder.
Omit the bounds to infer them from observations.

Compare `scene.frames` with `actor.trajectory.frames` for gaps and check `interpolated_frames`
for derived states. [Resampling](participant.md#tactics2d.participant.trajectory.Trajectory.resample)
keeps dimensions and confidence only on exact observations.

Keep a stable `recording_id` and time origin across batches so [validate_manifests](#tactics2d.scenario.validate_manifests)
can detect overlaps. A failed [export](#tactics2d.scenario.ScenarioBuilder.export) may leave partial files.
Only a complete batch has a `manifest.csv`.

## Participants and maps

- IDs retain their types. The ego, targets, groups and `include_ids` must be present in every window. Use `target_selector` for per-window choices.
- [ParticipantFilter](#tactics2d.scenario.ParticipantFilter) matches parser labels or lowercase class names. Duration counts available states including interpolated ones, divided by `fps`.
- The builder isolates window copies. Direct [select](#tactics2d.scenario.ParticipantFilter.select) calls share participants. Keep callbacks read-only and thread-safe.
- [MapFilter](#tactics2d.scenario.MapFilter) follows the [map extraction rules](map.md). Inspect `external_links` for removed relations and [validate](#tactics2d.scenario.Scenario.validate) for gaps, bounds and topology.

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
