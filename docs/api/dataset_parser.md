<div class="page-path">Python API <span>/</span> tactics2d.dataset_parser</div>

# Dataset parsers {#dataset-parsers}

Read a recording into [participants](participant.md) keyed by track ID.
Each participant has a trajectory. Use a matching map to identify which
lanes a vehicle followed.

## Read an Argoverse 2 track {#read-track}

This example creates a temporary Parquet file with two observations of a
car moving north at 5 m/s. Run it from the Tactics2D repository root to
use the example map in the next step.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from tactics2d.dataset_parser import Argoverse2Parser

tracks = pd.DataFrame(
    {
        "track_id": "7",
        "object_type": "vehicle",
        "timestep": [0, 1],
        "position_x": 98.4,
        "position_y": [45.0, 45.5],
        "heading": 1.5708,
        "velocity_x": 0.0,
        "velocity_y": 5.0,
    }
)
with TemporaryDirectory() as folder:
    tracks.to_parquet(Path(folder, "tracks.parquet"), engine="fastparquet", index=False)
    participants, span = Argoverse2Parser().parse_trajectory("tracks.parquet", folder)

car = participants["7"]
print(span)
print(car.trajectory.get_state(100).location)
```

<div class="output-caption">Output</div>

```text
(0, 100)
(98.4, 45.5)
```

The parser converts the two 10 Hz time steps to timestamps of 0 and 100 ms.
The car moves 0.5 metres along the y axis. Look up the track with the ID
as stored in the file, here the string `"7"`. To read an actual scene,
supply its Parquet filename and directory to `parse_trajectory()`.

## Match observations to lanes {#lane-sequence}

The synthetic coordinates above are in the local frame of the
[SUMO sample](map.md#sumo). With a real Argoverse 2 recording, load the
corresponding map JSON using `Argoverse2Parser.parse_map(file, folder)`.

```python
from tactics2d.dataset_parser import extract_lane_sequence
from tactics2d.map.parser import NetXMLParser

map_ = NetXMLParser().parse("tests/cases/NetXMLSamples/lefthand.net.xml")
sequence = extract_lane_sequence(car, map_, min_dwell_frames=2)
print([map_.lanes[i].custom_tags["sumo_id"] for i in sequence])
```

<div class="output-caption">Output</div>

```text
['SC_1']
```

Both observations match the same lane. `extract_lane_sequence()` skips
unmatched observations, collapses repeated matches and drops runs shorter
than `min_dwell_frames`. The default of five samples would discard this
two-sample track. The example prints the original SUMO ID for clarity.

Use `match_lane_for_state()` for a single pose. For several vehicles,
`extract_all_lane_sequences()` selects vehicles present at `reference_frame`
and uses the full recording to derive route hints. These hints can include
future observations. Keep them out of predictions meant to use only history.

## Choose a parser {#choose-parser}

| Recording | Entry point | What to provide |
| --- | --- | --- |
| Argoverse 2 | `Argoverse2Parser` | Trajectory Parquet and map JSON from the same scene |
| [WOMD](../dataset_support/womd.ipynb) | `WOMDParser` | A TFRecord shard and a scenario index or ID |
| [NuPlan](../dataset_support/nuplan.ipynb) | `NuPlanParser` | A log database and the map for its location |
| highD, inD, rounD, exiD, uniD | `LevelXParser("highD")` | Dataset name, recording ID and folder |
| [CitySim](../dataset_support/citysim.ipynb), INTERACTION, NGSIM | `CitySimParser`, `InteractionParser`, `NGSIMParser` | Trajectory files in the dataset's CSV format |
| [DLP](../dataset_support/dlp.ipynb), [DriveInsight](../dataset_support/driveinsightd.ipynb) | `DLPParser`, `DriveInsightDParser` | Dataset-specific scene files |

For WOMD, reuse the same parser, shard and scenario selection for
`parse_trajectory()` and `parse_map()`. The parser can reuse the most
recently decoded scenario. See [routing on WOMD](../tutorial/routing.ipynb)
for an end-to-end example.

::: tactics2d.dataset_parser
    options:
        heading_level: 2
        toc_label: Dataset parser API
        members_order: [__all__, source]
        separate_signature: true
