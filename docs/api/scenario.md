<div class="page-path">Python API <span>/</span> tactics2d.scenario</div>

# Standalone scenarios

Parse each recording once and export independent files offline. Each file contains native
participants, trajectories, annotations and an optional map. Reading a file needs no source data.

## Export a recording

Use `people, times` from `parse_trajectory()` and the map from `parse_map()` or `None`.
Use the same unique recording ID and timestamp origin across batches of one recording.

```python
from tactics2d.scenario import (
    MapFilter, ParticipantFilter, Region, Scenario, ScenarioBuilder, validate_manifests,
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

Run the [AV2 example](../tutorial/export_scenario.py) from the project root after installation.
Point `AV2_SCENE` at one directory containing a single trajectory parquet and map JSON.

```bash
python docs/tutorial/export_scenario.py "$AV2_SCENE" samples --workers 2
```

Choose `--format pt` for PyTorch. Use `--config` with a TacticsNet YAML file (requires
PyYAML) or a research profile JSON. The Python API accepts a mapping via `export_config`.
Conversion settings read `data_processing.target_FPS` (Hz), `scenario_time_length`,
optional `stride_ms` and `target_frame_length` (ms). Research profiles use
`sample_rate_hz` and the sum of `history_steps` and `future_steps`. At 10 Hz, 40 or 80 steps
give 4 or 8 seconds. Source paths, output paths, model settings and task splits are ignored.

## Timing and audit

Input times are inclusive first and last observations in milliseconds. Output windows are
half-open. At 10 Hz the first 4 s window starting at zero samples 0 through 3900 ms. The next
starts at 4000 ms. Each grid offset is rounded down independently. Choose a whole number of
sample periods. Both `windows` and `export` reject strides shorter than the duration and stop
when the final grid point would exceed the last input timestamp.

Actors may enter or exit during a window. Inspect each trajectory's frames separately.
Interpolation uses two observations within the window, by default at most one source period
apart rounded up to milliseconds. Unknown rates use exact matches only. Set `max_gap_ms=0`
to disable interpolation. Recorded per-frame length, width, height (metres) and confidence
are preserved on exact observations only. See `interpolated_frames` for derived timestamps. Signal states
are restricted to the window and the inclusive end of the input recording, even if the
last output period extends beyond it. Reading a derived speed before export does not turn
it into a measured scalar. Velocities are interpolated in m/s, then speed is derived
when no explicit scalar was supplied.

A single `build` call is stateless. Check multiple batches using
`validate_manifests(path_a, path_b)`. This only checks intervals per recording ID. Renamed
recordings, upstream processing and task-specific leakage require separate checks.
The example uses the entire window for selection. If a task imposes an observation cutoff,
restrict the trajectory buffer's `time_range` and actor selection accordingly.

Use a new or empty output directory. Missing required actors, empty windows and unsupported
clipping abort the batch. Partial files may remain. Only a successful export publishes
`manifest.csv`, ordered by time, with interval, actor counts, JSON role IDs and diagnostics.

## Read one file

```python
import csv

with manifest.open(encoding="utf-8", newline="") as f:
    first = next(csv.DictReader(f))
scene = Scenario.load(manifest.parent / first["file"])
scene.set_ego("AV")
scene.set_targets(["AV"])
scene.add_group("focus", ["AV"])
print(scene.validate())
scene.visualize(labels=True)
scene.save("annotated.pt")  # or annotated.tactics
```

Positions use map metres and headings use radians. IDs retain their types, including
`0`, `1`, `"1"`, `"001"` and `"AV"`. Supply ego, targets and groups before filtering
to protect mandatory actors. Use read-only, thread-safe callbacks with concurrent exports.

By default `MapFilter` selects whole features and can expand relation hops. Removed
lane relations are recorded in `external_links`. Exact clipping requires zero hops and
simple contiguous paired boundaries. After a cut, lateral neighbors must still share
a boundary segment. For existing neighbors on the same SUMO edge, independently
offset borders may differ by up to 0.05 m over their longitudinal overlap.
Point contact alone leaves the link in `external_links`. Split or ambiguous shapes
and segmented rules raise errors. Invalid source outlines with usable explicit centerlines are retained with a
warning in selection mode. Use `validate()` for map and trajectory diagnostics.

ROI batches reuse the map bounding-box index and build extra spatial and association
lookups once per batch. Do not modify the source during iteration. Junction polygons,
signal positions and referenced lights participate in selection. Independently
selected signs and stop lines also bring in rules that reference them through
`ways`. Whole-feature selection includes referenced roadlines. Clipping retains
only references to surviving roadlines and excludes standalone markings that
merely touch the region. OpenDRIVE movements
follow native travel direction and section-specific links. A local SUMO turn must follow
directed successors through the specified via lane and all subsequent internal
stages to the exit. A cut along this path removes the turn. A selected junction
can have no surviving movements. Selection preserves complete shapes, including parts outside the ROI.

NumPy arrays in metadata retain their shape, including empty axes. Use boolean, integer,
floating-point or Unicode arrays. Object arrays are rejected before writing.

Both formats preserve the sample map's effective boundary in the optional
`map_boundary` field, ordered as `(min_x, max_x, min_y, max_y)` in metres.
Readers derive bounds from geometry for older samples that omit the field.

Both formats store data records tagged `tactics2d.scenario/1`. The native file uses gzip
JSON with WKB geometry. PyTorch files load on CPU with `weights_only=True`. Legacy pickled
objects, custom actors or map extensions and model runtime state require separate adapters.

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
