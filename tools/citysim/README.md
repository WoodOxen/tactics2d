# CitySim tools

Run from the repository root with Tactics2D installed. These tools use local
files and new output directories. Keep the original recordings, imagery,
maps and generated indices outside the repository. The V4 and V5 labels
below refer to the working map revisions and catalog schema used here.
They are not release numbers assigned by the dataset authors.

## Screen a recording

For local tracks, create a site directory and put this in `citysim.json`.

```json
{"fps": 30, "target_fps": 10}
```

Use `fps: 10` only when the input frames were renumbered at 10 Hz. For GPS
data add the sibling `xodr_file`, calibrated `course_axis_deg` and
`offset_m` described in the [parser guide](../../docs/api/dataset_parser.md).
The directory name identifies the site. Do not share calibration across sites.

```sh
python tools/citysim/build_catalog.py inputs/site/recording.csv \
  inputs/site/citysim.json out/index
```

```python
from tactics2d.dataset_parser import CitySimCatalog

catalog = CitySimCatalog("out/index")
source = "inputs/site/recording.csv"
starts = catalog.windows("recording.csv", mode="local")
if starts:
    agents, targets, road = catalog.load_window(
        "recording.csv", starts[0], mode="local", source=source
    )
```

Use `mode="joint"` in both calls for a projected index. This builder makes
one index per CSV. It copies the configuration and map assets into the
index, records a checksum of the CSV, and leaves the recording in place.
The reader verifies files against the manifest. Use trusted manifests.

The builder takes consecutive four-second windows from the first retained
timestamp. A window needs at least one complete 40-frame track. It keeps
partial neighbours and considers them when grading. See `report/windows.csv`
for flagged target and neighbour IDs. Duplicate source keys abort the build,
including duplicates outside the selected grid. Check recording identity
before attempting to recover conflicting IDs.

- A means no enabled rule fired. B includes raw gaps, local region departures,
  heading disagreement over 50 degrees for at least 5 m of motion in one second,
  or a one-second displacement differing by over 8 m from the endpoint speed estimate.
- C includes 10 Hz gaps, missing GPS sentinels when omission is enabled,
  projected centres outside the driving surface, speed outside 0 to 70 m/s,
  or a 100 ms step over 7 m or over the endpoint speed estimate by more than 2 m.
- Select `quality="AB"` to include warnings or `quality="all"` to investigate
  flagged windows. A vehicle centre on the boundary counts as inside. This
  does not check the whole footprint, lane identity or traffic rules.

Local mode checks motion only unless a sibling `lane_regions.json` is present.
Its `site` must match the configuration directory, `axis` must be
`image X right, Y down`, `unit` must be `m`, and each entry in `polygons`
must have an `xy` list of vertex pairs. With regions, a pre-existing
`lane_graph.json` can also be carried through for `catalog.local_lanes()`.
No local geometry is inferred from the CSV.

## Rebuild a V5 map

This optional recipe requires the exact input named in [map_versions.json](map_versions.json).
Unmodified vendor files and other revisions will fail the input checksum.
The catalog builder above works independently with a calibrated map.
Geometry checks remain active with optimized Python. The repair tool and
the SUMO report readers reject XML documents with a DTD.

```sh
python tools/citysim/repair_map.py v4/Intersection_A.xodr out/Intersection_A
```

- At intersection A, recover the two travel directions on road 78 from
  neighbouring widths and links on 53 and 43, and correct the width and
  offset on 1435. At B, remove numerical endpoint slivers on 807 and 809,
  retire a zero-width driving lane on 83 and refit 118 with endpoint tangents.
- Archive the self-intersecting turns and their junction connections
  in `excluded.xml` (three at A and seven each at D and E).
  The other three maps pass through unchanged.
- The script checks the output digest before writing. Floating-point results
  may vary by platform. The reference run used Linux, Python 3.11, NumPy 2.2.6
  and SciPy 1.15.3. Keep the original map. Geometry changes outside observed
  track coverage rely on map continuity and require independent field review.

## Check connections with SUMO

Use trusted local inputs and a trusted SUMO installation. The checker looks
for both `netconvert` and `sumo` in the directory given by `--sumo-bin`, then
in `$SUMO_HOME/bin` if no directory was supplied. If neither is configured,
it searches absolute directories on `PATH`. A missing executable in a
configured installation stops the check before creating output.

Set `SUMO_HOME` to the installation root containing both `bin` and `data`.
For a Python virtual environment with executable wrappers, leave
`SUMO_HOME` unset and pass the wrapper directory via `--sumo-bin`.
An incorrect `SUMO_HOME` can prevent netconvert from finding its OpenDRIVE
type mappings even when the executable is available.

```sh
python tools/citysim/check_sumo.py out/Intersection_A/Intersection_A.xodr out/sumo-A
```

Use `--sumo-bin /opt/sumo/bin` to choose a specific installation.
The default timeout is 300 seconds per process. Use `--timeout 600` for
longer runs. On timeout or process failure, the error identifies the log
in the output directory. Use a fresh output directory for each retry.

The check converts at 0.25 m curve resolution with lane shapes and a 0.3 m
minimum geometry distance. It tries each eligible adjacent external lane
pair and checks the reported departure and arrival lanes with timeout
teleportation disabled. Inspect the conversion log and `routes.csv`.
The check exits nonzero on a failed pair. It does not prove global connectivity
or certify a route for other vehicle types.

<!-- markdownlint-configure-file {
  "MD043": {
    "headings": [
      "# CitySim tools",
      "## Screen a recording",
      "## Rebuild a V5 map",
      "## Check connections with SUMO"
    ]
  }
} -->
