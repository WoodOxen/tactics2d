# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Index spatial and semantic map associations for extraction."""

from collections import defaultdict
from itertools import chain

from shapely import STRtree
from shapely.geometry import Point, Polygon
from shapely.geometry.base import BaseGeometry

from .clipping import lane_shape
from .regulations import lane_members, restriction_members
from .topology import LANE_LISTS, road_lane


def _extra_geometry(element):
    tags = element.custom_tags or {}
    geometry = tags.get("geometry")
    if isinstance(geometry, BaseGeometry):
        yield geometry
    position = getattr(element, "position", None)
    if isinstance(position, (Point, list, tuple)):
        yield Point(position)
    shape = tags.get("shape")
    if shape is not None and len(shape) >= 3:
        yield Polygon(shape)
    if tags.get("x") not in (None, "") and tags.get("y") not in (None, ""):
        yield Point(float(tags["x"]), float(tags["y"]))


class MapIndex:
    """Build once per batch. Native Map indexes lanes, lines, nodes and areas."""

    def __init__(self, source):
        self.source = source
        self.order = {}
        for group in (
            source.lanes,
            source.areas,
            source.roadlines,
            source.nodes,
            source.regulations,
            source.junctions,
        ):
            self.order.update({key: i for i, key in enumerate(group)})
        # Initialize the native cache before starting workers. Some generators fill
        # dictionaries directly, so keep a fallback for their unregistered features.
        registered = set(source.query_bbox(source.boundary))
        extras = []
        for group in (source.lanes, source.areas, source.roadlines, source.nodes):
            for key, item in group.items():
                if key not in registered:
                    if group is source.lanes:
                        geometry = lane_shape(item)
                    else:
                        geometry = item.location if group is source.nodes else item.geometry
                    extras.append((key, geometry))
        self.rules = defaultdict(set)
        self.junctions = defaultdict(set)
        for key, rule in source.regulations.items():
            for member in chain(rule.nodes, lane_members(rule), restriction_members(rule)):
                self.rules[member].add(key)
            extras.extend((key, geom) for geom in _extra_geometry(rule))
        if source.junctions:
            self._index_junctions(source, extras)
        self.extra_ids = [key for key, _ in extras]
        self.extra = STRtree([geom for _, geom in extras]) if extras else None

    def _index_junctions(self, source, extras):
        edges = defaultdict(list)
        for key, lane in source.lanes.items():
            tags = lane.custom_tags or {}
            if "sumo_edge_id" in tags:
                edges[tags["sumo_edge_id"]].append(key)
            road = road_lane(lane)
            if road:
                edges[road].append(key)
        for key, junction in source.junctions.items():
            extras.extend((key, geom) for geom in _extra_geometry(junction))
            self._associate(key, junction, edges)

    def _associate(self, key, junction, edges):
        tags = junction.custom_tags or {}
        for name in LANE_LISTS:
            for lane in tags.get(name, ()):
                self.junctions[lane].add(key)
        if "from_edge" in tags:
            for lane in edges[tags["from_edge"]]:
                self.junctions[lane].add(key)
        for a, _ in junction.lane_links:
            if junction.incoming_road is None:
                self.junctions[a].add(key)
            else:
                for lane in edges[str(junction.incoming_road), str(a)]:
                    self.junctions[lane].add(key)
        for child in junction.connections.values():
            self._associate(key, child, edges)

    def query(self, region):
        """Return candidate IDs for a polygon in map coordinates, including bounding-box hits."""
        xmin, ymin, xmax, ymax = region.bounds
        ids = set(self.source.query_bbox((xmin, xmax, ymin, ymax)))
        if self.extra is not None:
            ids.update(self.extra_ids[i] for i in self.extra.query(region, predicate="intersects"))
        return ids

    def ordered(self, group, ids):
        """Yield retained elements of a map dictionary in their original order."""
        for key in sorted(group.keys() & ids, key=self.order.__getitem__):
            yield key, group[key]
