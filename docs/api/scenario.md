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
a boundary segment. Point contact alone leaves the link in `external_links`.
Split or ambiguous shapes and segmented rules raise
errors. Invalid source outlines with usable explicit centerlines are retained with a
warning in selection mode. Use `validate()` for map and trajectory diagnostics.

ROI batches reuse the map bounding-box index and build extra spatial and association
lookups once per batch. Do not modify the source during iteration. Junction polygons,
signal positions and referenced lights participate in selection. OpenDRIVE movements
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

::: tactics2d.scenario
    options: {toc_label: Scenario API}
