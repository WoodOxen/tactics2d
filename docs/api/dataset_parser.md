<div class="page-path">Python API <span>/</span> tactics2d.dataset_parser</div>

# Dataset parsers {#dataset-parsers}

Read recorded trajectories and maps, then match participants to lanes.

[Supported datasets](../dataset_support/index.md) · [Visualize a recording](../tutorial/dataset_visualization.ipynb)

For WOMD and nuPlan, a reconstructed lane can lack a source road line. Inspect
`lane.custom_tags["missing_line_ids"]` for unresolved boundary IDs by side. Missing
nuPlan speed limits are `None`.

## CitySim clocks and maps

Use `CitySimParser()` for raw 30 Hz frame numbers, `CitySimParser(fps=10)` for
renumbered 10 Hz files or `CitySimParser(target_fps=10)` to keep multiples of
three from raw data. Windows include both endpoints in absolute milliseconds.
Gaps remain gaps and duplicate vehicle timestamps raise an error. Local tracks
use the original axes in metres, course in radians and speed in m/s.

Map mode requires vehicle center longitude and latitude, a metric horizontal
OpenDRIVE projection and a site calibration. Save the following example as
`citysim.json` beside the CSV. Replace the illustrative values with measured ones.

```json
{"fps": 30, "target_fps": 10, "xodr_file": "site.xodr", "course_axis_deg": 90, "offset_m": [0, 0]}
```

```python
from tactics2d.dataset_parser import CitySimParser
from tactics2d.map.parser import XODRParser

parser = CitySimParser.from_config("site/citysim.json")
road_map = XODRParser().parse(str(parser.xodr_file))
agents, interval = parser.parse_trajectory("recording.csv", "site", time_range=(0, 3900))
```

Map yaw is counterclockwise from positive X, computed as `course_axis_deg - course`
and converted to radians. The fixed XY translation `offset_m` is applied after
projection. Calibrate each site separately. A missing GPS pair `(-1, -1)` raises
by default. Set `"skip_missing_gps": true` to warn and omit those samples.
Omit map options for recordings without GPS.

## CitySim quality catalog

Use a trusted, unpacked CitySim 4.0 or 5.0 resource pack with the original CSVs
bound by its CLI. The manifest is checked for data integrity. The default
selection excludes flagged targets and neighbours. The 5.0 local graphs use
image coordinates in metres with positive Y downwards. See the
[worked example](../dataset_support/citysim_catalog.ipynb).

```python
from tactics2d.dataset_parser import CitySimCatalog

catalog = CitySimCatalog("CitySim-5.0")
starts = catalog.windows("RoundaboutB-03.csv")
agents, targets, road = catalog.load_window("RoundaboutB-03.csv", starts[0])
```

Build a catalog from your own CSV and calibration with
`python tools/citysim/build_catalog.py site/recording.csv site/citysim.json out`.
Supply the original CSV via `source="site/recording.csv"` when loading a window.
See `tools/citysim/README.md` for screening limits and version-specific map repairs.

::: tactics2d.dataset_parser
    options: {toc_label: Dataset parser API}
