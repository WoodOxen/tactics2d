# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Spatial candidates and native movement lookups for local scenario maps."""

from collections import defaultdict
from copy import copy, deepcopy

from shapely import STRtree
from shapely.geometry import LinearRing, Point, Polygon
from shapely.geometry.base import BaseGeometry

_LANE_LISTS = ("lane_ids", "incoming_lanes", "inside_lanes", "outgoing_lanes")


def _road_lane(lane):
    tags = lane.custom_tags or {}
    if "xodr_road_id" in tags and "xodr_lane_id" in tags:
        return str(tags["xodr_road_id"]), str(tags["xodr_lane_id"])
    return None


class Movements:
    """Match road-local identifiers only through actual directed native lane edges."""

    def __init__(self, lanes, cuts=()):
        self.lanes = lanes
        self.cuts = cuts
        self.sumo = {}
        self.via = {}
        self.contacts = set()
        for key, lane in lanes.items():
            tags = lane.custom_tags or {}
            if "sumo_edge_id" in tags:
                self.sumo[tags["sumo_edge_id"], str(tags["sumo_lane_index"])] = key
                self.via[tags["sumo_id"]] = key
            origin = _road_lane(lane)
            if origin is None:
                continue
            for peer in lane.successors:
                if self.connected(key, peer):
                    self._add_contact(origin, lane, lanes[peer])

    def connected(self, first, second):
        return (
            first in self.lanes
            and second in self.lanes
            and (first, "end") not in self.cuts
            and (second, "start") not in self.cuts
        )

    def _add_contact(self, origin, lane, peer):
        target = _road_lane(peer)
        if target is None or origin[0] == target[0]:
            return
        # The parser resolves section IDs and junction ends before linking native lanes.
        # A reverse traversal leaves the connecting road at its travel-oriented end.
        enter = "start" if (peer.custom_tags or {}).get("xodr_forward", True) else "end"
        leave = "end" if (lane.custom_tags or {}).get("xodr_forward", True) else "start"
        self.contacts.add((origin, target, enter))
        self.contacts.add((target, origin, leave))

    def has_link(self, connection, pair):
        a, b = pair
        if connection.incoming_road is None:
            return self.connected(a, b)
        return (
            (str(connection.incoming_road), str(a)),
            (str(connection.connecting_road), str(b)),
            connection.contact_point,
        ) in self.contacts

    def has_sumo(self, tags):
        a = self.sumo.get((tags["from_edge"], str(tags.get("from_lane"))))
        b = self.sumo.get((tags.get("to_edge"), str(tags.get("to_lane"))))
        if not tags.get("via"):
            return self.connected(a, b) and b in self.lanes[a].successors

        first = self.via.get(tags["via"])
        if (
            b not in self.lanes
            or not self.connected(a, first)
            or first not in self.lanes[a].successors
        ):
            return False

        # A turn can span several internal stages. Never detour through another
        # ordinary road, even if it eventually reaches the same destination.
        pending = [first]
        seen = set()
        while pending:
            current = pending.pop()
            if current in seen or not (self.lanes[current].custom_tags or {}).get("is_internal"):
                continue
            seen.add(current)
            for peer in self.lanes[current].successors:
                if not self.connected(current, peer):
                    continue
                if peer == b:
                    return True
                pending.append(peer)
        return False

    def junction(self, source, spatial=False):
        tags = source.custom_tags or {}
        if "from_edge" in tags:
            return deepcopy(source) if self.has_sumo(tags) else None
        local = copy(source)
        local.lane_links = [pair for pair in source.lane_links if self.has_link(source, pair)]
        local.connections = {}
        for key, connection in source.connections.items():
            child = self.junction(connection)
            if child is not None:
                local.connections[key] = child
        local.custom_tags = deepcopy(tags)
        for name in _LANE_LISTS:
            if name in tags:
                local.custom_tags[name] = [i for i in tags[name] if i in self.lanes]
                spatial |= bool(local.custom_tags[name])
        return local if spatial or local.connections or local.lane_links else None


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
                    geometry = item.location if group is source.nodes else item.geometry
                    # An ROI can lie entirely inside a lane without touching its outline.
                    if group is source.lanes and isinstance(geometry, LinearRing):
                        geometry = Polygon(geometry)
                    extras.append((key, geometry))
        self.rules = defaultdict(set)
        self.junctions = defaultdict(set)
        for key, rule in source.regulations.items():
            tags = rule.custom_tags or {}
            for member in (
                *rule.ways,
                *rule.relations,
                *tags.get("lane_ids", ()),
                *tags.get("lane_connector_ids", ()),
                tags.get("lane_id"),
            ):
                self.rules[member].add(key)
            extras.extend((key, geom) for geom in _extra_geometry(rule))
        self._index_junctions(source, extras)
        self.extra_ids = [key for key, _ in extras]
        self.extra = STRtree([geom for _, geom in extras]) if extras else None

    def _index_junctions(self, source, extras):
        edges = defaultdict(list)
        for key, lane in source.lanes.items():
            tags = lane.custom_tags or {}
            if "sumo_edge_id" in tags:
                edges[tags["sumo_edge_id"]].append(key)
            road = _road_lane(lane)
            if road:
                edges[road].append(key)
        for key, junction in source.junctions.items():
            extras.extend((key, geom) for geom in _extra_geometry(junction))
            self._associate(key, junction, edges)

    def _associate(self, key, junction, edges):
        tags = junction.custom_tags or {}
        for name in _LANE_LISTS:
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
        xmin, ymin, xmax, ymax = region.bounds
        ids = set(self.source.query_bbox((xmin, xmax, ymin, ymax)))
        if self.extra is not None:
            ids.update(self.extra_ids[i] for i in self.extra.query(region, predicate="intersects"))
        return ids

    def ordered(self, group, ids):
        for key in sorted(group.keys() & ids, key=self.order.__getitem__):
            yield key, group[key]
