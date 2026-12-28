<div class="page-path">Python API <span>/</span> tactics2d.map</div>

# Maps and lanes

Import [OSM](#tactics2d.map.parser.OSMParser){#imported-geometry}, [SUMO](#tactics2d.map.parser.NetXMLParser){#routing-on-sumo-networks} or [OpenDRIVE](#tactics2d.map.parser.XODRParser){#routing-on-opendrive-networks} maps, or generate a road network.
Use [lane centerlines](#tactics2d.map.element.Lane.centerline){#lane-centerlines} and connections for [routing](routing.md).

[Visualize a map and its traffic](../tutorial/dataset_visualization.ipynb)

## Extract a local map

```python
from shapely.geometry import box
from tactics2d.map.extraction import validate_map

local, external = map_.extract(region=box(0, -5, 80, 5), mode="select", topology_depth=1)
warnings = validate_map(local)
```

Coordinates stay in map metres. The two results are an independent map and a record of
excluded lane links. `select` keeps whole features, including centerline-only lanes.
The selected map carries connector access inherited from removed endpoints. OSM turn
restrictions require all their members. SUMO movements require the full internal path
from entry through the specified via lane to the exit.

Use `mode="clip"` with zero extra hops for a contiguous cut. Cutting through a lane
requires both side boundaries. Use `select` for a centerline-only lane. A stop applies only when its
projection lies on the retained section. Partial cuts across segmented rules, changing
stop assignments or ambiguous geometry raise `ValueError`. A lateral link needs a shared
segment. On consecutive lanes of the same SUMO edge a lateral offset up to 1 cm is
allowed where the sides overlap lengthwise. Point contact is insufficient.

If a retained Lanelet2 rule requires a road line outside the clip, use `select` to
keep the whole rule. A clipped marking alone does not pull in incomplete rules for other roads.

For repeated queries on an unchanged map, pass `index=MapIndex(map_)` to
`MapFilter.extract` and reuse that index. Both classes live in `tactics2d.map.extraction`.
Rebuild the index after editing the map. The map's own spatial queries reflect calls to
`Lane.set_centerline()` on lanes without an outline.
An optional `time_range=(start, stop)` limits signal history to a half-open interval in ms.
Inspect `Junction.custom_tags["unresolved_lane_links"]` for unresolved OpenDRIVE lane pairs.

::: tactics2d.map.extraction
    options: {toc_label: Map extraction API}

::: tactics2d.map
    options: {toc_label: Map API}

::: tactics2d.map.element
    options: {toc_label: Map elements}

::: tactics2d.map.query
    options: {toc_label: Map queries}

::: tactics2d.map.parser
    options: {toc_label: Parsers}

::: tactics2d.map.converter
    options: {toc_label: Format conversion}

::: tactics2d.map.generator
    options: {toc_label: Road generation}
