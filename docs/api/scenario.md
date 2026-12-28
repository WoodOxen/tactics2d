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

```python
from tactics2d.scenario import ParticipantFilter

policy = ParticipantFilter(types=("vehicle",))
selected = policy.select(scene.participants, region=None, required=set(), fps=scene.fps)
```

Use a polygon or multipolygon for `region`, or `None` to skip spatial filtering.
Pass mandatory IDs as a set (`set()` for none) and the window's positive sampling
rate in Hz. The new dictionary and `custom_filter` share the input participants.
Treat these objects as read-only.
Positions use metres and headings use radians. Keep callbacks thread-safe during export.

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

## Offline inspection

```python
scene = Scenario.load("scene_0.tactics")
quality = scene.quality()
print(quality.coverage, quality.observed_coverage, quality.interpolation_fraction)
scene.inspect_html("inspection.html")
```

Open the HTML locally to play or scrub frames, pan, zoom, and select participants.
Missing states break the trail. The report embeds positions, annotations, map outlines and
diagnostics. Treat the file as scenario data when sharing.

Grid coverage counts timestamps with any state. Observed coverage requires at least one
state without a builder interpolation flag. Upstream interpolation is not identifiable.
Interpolation fraction counts actor-state pairs. A complete track may contain interpolation.
Map bounds are an axis-aligned extent, independent of lane membership.

## Per-track screening

Screening is opt-in. The thresholds below are examples. Preview a single decision before
applying the same rules at export.

```python
from tactics2d.scenario import QualityRules

rules = QualityRules(
    scope="ego", min_coverage=0.9, min_observed_coverage=0.4,
    min_continuous_frames=20, max_speed_mps=60, max_accel_mps2=12,
    min_lane_fraction=0.8, proximity_m=15, min_proximity_frames=5,
)
result = rules.evaluate(scene)
print(result.accepted, result.missing_role, result.tracks)
manifest = builder.export(
    "screened", ego_id="AV", duration_s=4, fps=10, quality_rules=rules,
)
```

- Choose `ego`, `targets` (default) or `all`. Every selected track must pass. Missing roles
  or unavailable required measurements fail the check. A missing mandatory ID supplied
  to the builder still raises an error.
- Coverage uses the entire grid. Only observed coverage excludes builder interpolation.
  Gaps break continuity, motion and proximity runs. Speed (m/s) uses consecutive position
  differences. Acceleration (m/s²) divides the change in velocity vectors by the elapsed
  time between segment midpoints and requires three consecutive states.
- Lane fraction uses stored positions inside or on valid lane polygons, ignoring invalid
  outlines. Proximity counts consecutive frames within the specified distance in metres
  of the same participant. It suggests potential interaction. Both checks are opt-in.
- `limit` counts candidate windows. `screening.jsonl` logs timing, rules, measurements and
  failed checks for each candidate in order. Only passing samples are saved and indexed.
  Rejection never shifts windows. If all fail, the audit remains and export raises ValueError.

## Batch metrics and storage benchmark

Use `builder.export(..., limit=100)` for the first 100 complete windows or omit the
limit for the whole recording. Manifests append quality counts and `sample_bytes`.
The benchmark creates a temporary batch, checks manifest intervals, reloads every file
and verifies its identity, timing and counts. It cleans up on success or failure.

```python
from tactics2d.scenario import benchmark_export

result = benchmark_export(builder, duration_s=4, fps=10, workers=1, limit=100)
print(result.samples_per_second, result.load_p95_ms, result.sample_bytes)
```

Export timing includes building, validation, saving and indexing after parsing.
Sequential load times include validation and may benefit from filesystem caches.
P95 uses nearest rank. Sample bytes exclude the manifest. The [highD benchmark](../tutorial/benchmark_scenario.py)
takes the parent directory of `map` and `trajectory_sample`.

```bash
python docs/tutorial/benchmark_scenario.py "$SAMPLE_ROOT" --workers 1 2 4 --repeat 3
```

### Parallel export and batch reads

One worker runs inline. Multiple workers use threads by default. For CPU-intensive
exports, try `backend="process", workers=4`. Both backends preserve manifest order.
Use a standalone script with an `if __name__ == "__main__":` guard. The process pool
uses the system default start method. With spawn, each worker receives a copy of the
recording. Budget memory accordingly and use picklable inputs and module-level
callbacks. Prefer the default mode for notebooks or lambdas.

`Scenario.save` and `builder.export` accept a gzip `compression_level` of 0–9 (default 9)
for `.tactics` only. The example below adds a second pass in batches of 16 after
sequential loading. `batch_samples_per_second` includes validation but excludes
catalog construction and may benefit from warm caches. `bytes_per_sample` excludes
the manifest and audit. Compare settings on the target recording and storage device.

```bash
python docs/tutorial/benchmark_scenario.py "$SAMPLE_ROOT" --backend process --workers 1 2 4 --batch-size 16 --repeat 3
```

`iter_batches` accepts search filters and returns lists in manifest order, including
a short last batch. It uses bounded prefetch with multiple reader threads (one worker
by default). The manifest index remains in memory.

```python
from tactics2d.scenario import ScenarioCatalog

catalog = ScenarioCatalog("samples/manifest.csv")
for batch in catalog.iter_batches(16, workers=2, require_lanes=True):
    print([scene.id_ for scene in batch])
```

## Search and package locally

`ScenarioCatalog` audits overlaps across recordings with the same ID, then indexes CSV rows
in memory. Searching by recording, typed ego ID, participant count, observed coverage and
lane presence does not decode scene files. Older manifests support basic searches but
raise an error for filters requiring unavailable quality counts.

Individual loads, batches and ZIP exports verify matching rows against the stored sample.
They reject stale role IDs, timing, counts, observed coverage or lane counts when those
columns are present. Search alone uses the CSV and cannot detect changed files or rows
excluded by a stale filter. After reannotation, regenerate the manifest before querying.
These checks do not verify every coordinate or provide a file checksum.

The threshold below is an example. Packing loads and checks matching samples, assigns unique
filenames and includes a new manifest. Choose a new file. Extract it to query the subset.

```python
from tactics2d.scenario import ScenarioCatalog

catalog = ScenarioCatalog("samples/manifest.csv")
filters = dict(ego_id="AV", min_observed_coverage=0.9, require_lanes=True)
matches = list(catalog.search(**filters))
if matches:
    first = matches[0].load()
    catalog.pack("selected.zip", **filters)
```

## Optional SUMO replay example

The [TraCI example](../tutorial/replay_scenario.py) starts its own local SUMO process.
Install SUMO and Python traci separately. Each vehicle argument is a JSON array of a
typed source ID, SUMO edge ID and lane index. Use complete, single-lane vehicle tracks
on a uniform integer-millisecond grid. The example converts vehicle centers to front
bumper positions and mathematical radians to clockwise degrees from north.

The example parameters below are specific to two vehicles in the first highD 01 window
and a particular straight-road network. The illustrative Y offset is approximate.
Check the coordinate axes, translation and road bindings for your network. Forced
placement checks command readback only. Assess physical alignment separately.

```bash
python docs/tutorial/replay_scenario.py scene_40.tactics highD_2.net.xml \
  --vehicle '[2,"1_main_0",0]' --vehicle '[3,"2_main_0",1]' --offset 0 41.4
```

::: tactics2d.scenario
    options: {toc_label: Scenario API}
