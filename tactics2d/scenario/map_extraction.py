# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Extract independent local maps without inventing connections at crop boundaries."""

from copy import deepcopy
from dataclasses import dataclass
from math import isfinite

from shapely.geometry import LinearRing, LineString, Point, Polygon
from shapely.ops import substring

from tactics2d.map.element import Map

from .map_index import MapIndex, Movements
from .selection import check_region

RELATIONS = ("predecessors", "successors", "left_neighbors", "right_neighbors")
ELEMENTS = {
    "nodes": "node",
    "roadlines": "roadline",
    "lanes": "lane",
    "areas": "area",
    "junctions": "junction",
    "regulations": "regulatory",
}


def _lines(element):
    return {key for ids in element.line_ids.values() for key in ids}


def _shape(lane):
    return Polygon(lane.geometry) if isinstance(lane.geometry, LinearRing) else lane.geometry


def _clip_line(line, region, key):
    part = line.intersection(region)
    if not isinstance(part, LineString) or part.is_empty or part.length == 0:
        raise ValueError(f"Cannot clip {key!r} to one connected line. Enlarge ROI or use select")
    if line.project(Point(part.coords[0])) > line.project(Point(part.coords[-1])):
        part = part.reverse()
    return part


def _clip_lane(lane, region):
    if not _shape(lane).is_valid:
        raise ValueError(f"Cannot clip invalid outline on lane {lane.id_!r}")
    if region.covers(_shape(lane)):
        return
    if {"access_segments", "boundary_segments"}.intersection(lane.custom_tags or {}):
        raise ValueError(f"Cannot rebase segmented rules on lane {lane.id_!r}. Use select")
    if lane.left_side is None or lane.right_side is None:
        raise ValueError(f"Lane {lane.id_!r} has no paired sides for clipping")
    left = _clip_line(lane.left_side, region, lane.id_)
    right = _clip_line(lane.right_side, region, lane.id_)
    ring = LinearRing([*left.coords, *reversed(right.coords)])
    expected = _shape(lane).intersection(region)
    if (
        not Polygon(ring).is_valid
        or not isinstance(expected, Polygon)
        or Polygon(ring).symmetric_difference(expected).area > 1e-7
        or not region.buffer(1e-7).covers(Polygon(ring))
    ):
        raise ValueError(f"Ambiguous clipped outline for lane {lane.id_!r}")
    lane.geometry = ring
    lane.left_side = left
    lane.right_side = right
    center = lane.explicit_centerline
    lane.set_centerline(_clip_line(center, region, lane.id_) if center is not None else None)


def _overlapping_section(line, other):
    """Limit a divider to the longitudinal span of the opposite divider."""
    start = line.project(Point(other.coords[0]))
    end = line.project(Point(other.coords[-1]))
    return substring(line, start, end)


def _shares_divider(lane, relation, peer):
    side = lane.left_side if relation == "left_neighbors" else lane.right_side
    if side is None:
        side = _shape(lane).boundary
    # Opposing traffic can share the same side. Ignore point contacts and snap
    # roundoff from independent cuts to a sub-micrometre grid in map coordinates.
    sides = (peer.left_side, peer.right_side)
    if peer.left_side is None or peer.right_side is None:
        sides = (_shape(peer).boundary,)
    if any(side.intersection(other, grid_size=1e-7).length > 0 for other in sides):
        return True

    # SUMO offsets centimetre-rounded centerlines independently. Allow 5 cm
    # between facing borders only for native neighbors on the same edge.
    edge = (lane.custom_tags or {}).get("sumo_edge_id")
    if edge is None or edge != (peer.custom_tags or {}).get("sumo_edge_id"):
        return False
    other = peer.right_side if relation == "left_neighbors" else peer.left_side
    if other is None or side.is_ring or other.is_ring:
        return False
    a = _overlapping_section(side, other)
    b = _overlapping_section(other, side)
    return min(a.length, b.length) > 1e-7 and a.hausdorff_distance(b) <= 0.05


def _separate_links(result, cuts=()):
    external = {}
    clipped = {key for key, _ in cuts}
    retained = result.lanes.keys()
    for key, lane in result.lanes.items():
        for rel in RELATIONS:
            values = getattr(lane, rel)
            removed = values - retained
            if rel in ("predecessors", "successors"):
                a, b = ("start", "end") if rel == "predecessors" else ("end", "start")
                removed.update(i for i in values if (key, a) in cuts or (i, b) in cuts)
            elif clipped:
                removed.update(
                    i
                    for i in values & retained
                    if (key in clipped or i in clipped)
                    and not _shares_divider(lane, rel, result.lanes[i])
                )
            if removed:
                external.setdefault(key, {})[rel] = removed
            setattr(lane, rel, values - removed)
    return external


def _time_filter(map_, interval):
    if interval is None:
        return
    for rule in map_.regulations.values():
        tags = rule.custom_tags or {}
        if "states" in tags:
            tags["states"] = [
                s for s in tags["states"] if interval[0] <= s["time_ms"] < interval[1]
            ]


def _overlaps(region, shape):
    return region.intersects(shape) and not region.touches(shape)


def _spatial_lines(source, candidates, region, clip):
    # Bounding boxes can hit a corner or a hole without retaining the marking.
    for key in source.roadlines.keys() & candidates:
        geometry = source.roadlines[key].geometry
        if region.intersects(geometry) and not (clip and region.touches(geometry)):
            yield key


def _add_rules(index, result, rules, lines, nodes, clip):
    source = index.source
    for member in (*result.ids, *lines):
        rules.update(index.rules.get(member, ()))
    # A stop polygon may reference a signal outside the ROI.
    for _, rule in index.ordered(source.regulations, rules):
        rules.update((rule.custom_tags or {}).get("traffic_light_ids", ()))
    for _, original in index.ordered(source.regulations, rules):
        rule = deepcopy(original)
        tags = rule.custom_tags or {}
        for name in ("lane_ids", "lane_connector_ids"):
            if name in tags:
                tags[name] = [i for i in tags[name] if i in result.lanes]
        if "lane_id" in tags and tags["lane_id"] not in result.lanes:
            tags.pop("lane_id")
        if "traffic_light_ids" in tags:
            tags["traffic_light_ids"] = [
                i for i in tags["traffic_light_ids"] if i in source.regulations
            ]
        if "crosswalk_ids" in tags:
            tags["crosswalk_ids"] = [i for i in tags["crosswalk_ids"] if i in result.areas]
        nodes.update(rule.nodes)
        if not clip:
            lines.update(source.roadlines.keys() & rule.ways.keys())
        for attr in ("ways", "relations"):
            members = getattr(rule, attr)
            setattr(
                rule,
                attr,
                {i: v for i, v in members.items() if i in result.ids or i in lines or i in rules},
            )
        result.add_regulatory(rule)


def _local_lane(original, region, clip, cuts):
    key = original.id_
    lane = deepcopy(original)
    if clip:
        _clip_lane(lane, region)
        for offset, end in ((0, "start"), (-1, "end")):
            if any(
                getattr(original, side).coords[offset] != getattr(lane, side).coords[offset]
                for side in ("left_side", "right_side")
                if getattr(lane, side) is not None
            ):
                cuts.add((key, end))
    return lane


def _local_area(original, region, clip):
    key = original.id_
    area = deepcopy(original)
    if clip and not region.covers(area.geometry):
        part = region.intersection(area.geometry)
        if not isinstance(part, Polygon) or _lines(area):
            raise ValueError(f"Cannot safely clip area {key!r} with split or referenced edges")
        area.geometry = part
    return area


@dataclass(frozen=True)
class MapFilter:
    """Select whole elements or clip simple contiguous lanes within buffer_m metres.

    topology_depth expands the selection by adjacent hops. Exact clipping requires
    depth zero. Removed relations are recorded separately from navigable links.
    """

    buffer_m: float = 0
    topology_depth: int = 0
    mode: str = "select"

    def extract(self, source, region, time_range=None):
        """Return a new Map and external links for a half-open millisecond window.

        Raises ValueError for unsupported split geometries or inconsistent references.
        """
        return self._extract(source, region, time_range, None)

    def _extract(self, source, region, time_range, index):
        if self.mode not in {"select", "clip"} or self.buffer_m < 0 or not isfinite(self.buffer_m):
            raise ValueError("Invalid map mode or buffer")
        if not isinstance(self.topology_depth, int) or self.topology_depth < 0:
            raise ValueError("Invalid topology depth")
        if self.mode == "clip" and self.topology_depth:
            raise ValueError("Use select mode to expand beyond the clipping region")
        if region is None:
            if self.buffer_m or self.mode == "clip":
                raise ValueError("Map clipping or buffering requires a region")
            result = deepcopy(source)
            _time_filter(result, time_range)
            return result, _separate_links(result)
        region = check_region(region)
        if self.buffer_m:
            region = region.buffer(self.buffer_m)
        return self._select(index or MapIndex(source), region, time_range)

    def _select(self, index, region, time_range):
        source = index.source
        candidates = index.query(region)
        lane_ids = {
            k
            for k, lane in index.ordered(source.lanes, candidates)
            if lane.geometry is not None and _overlaps(region, _shape(lane))
        }
        for _ in range(self.topology_depth):
            neighbors = {
                n for k in lane_ids for rel in RELATIONS for n in getattr(source.lanes[k], rel)
            }
            lane_ids.update(neighbors.intersection(source.lanes))
        result = Map(source.name, source.scenario_type, source.country)
        lines = set()
        rules = candidates & source.regulations.keys()
        nodes = set()
        clip = self.mode == "clip"
        cuts = set()
        with result.batch_load():
            for key, original in index.ordered(source.lanes, lane_ids):
                lane = _local_lane(original, region, clip, cuts)
                result.add_lane(lane)
                lines.update(_lines(lane))
                rules.update(lane.regulatory_ids)
            for key, original in index.ordered(source.areas, candidates):
                if not _overlaps(region, original.geometry):
                    continue
                area = _local_area(original, region, clip)
                result.add_area(area)
                lines.update(_lines(area))
                rules.update(area.regulatory_ids)
            # A standalone stop line or sign can be the only location of a rule.
            lines.update(_spatial_lines(source, candidates - lines, region, clip))
            _add_rules(index, result, rules, lines, nodes, clip)
            for key, original in index.ordered(source.roadlines, lines):
                line = deepcopy(original)
                if clip:
                    line.geometry = _clip_line(line.geometry, region, key)
                result.add_roadline(line)
            for key, node in index.ordered(source.nodes, nodes | candidates):
                if key in nodes or region.covers(node.location):
                    result.add_node(deepcopy(node))
            movements = Movements(result.lanes, cuts)
            junctions = candidates & source.junctions.keys()
            for lane in lane_ids:
                junctions.update(index.junctions.get(lane, ()))
            for key, junction in index.ordered(source.junctions, junctions):
                local = movements.junction(junction, key in candidates)
                if local is not None:
                    result.add_junction(local)
        _time_filter(result, time_range)
        return result, _separate_links(result, cuts)


def validate_map(map_, interval):
    """Check references and travel-oriented connections without repairing source data."""
    warnings = []
    for element in [*map_.lanes.values(), *map_.areas.values()]:
        missing = (_lines(element) - map_.roadlines.keys()) | (
            set(element.regulatory_ids) - map_.regulations.keys()
        )
        if missing:
            raise ValueError(f"Element {element.id_!r} references missing map IDs {missing}")
        if element.geometry is None or element.geometry.is_empty:
            raise ValueError(f"Missing geometry on element {element.id_!r}")
        if not _shape(element).is_valid:
            center = getattr(element, "explicit_centerline", None)
            if center is not None and center.is_valid and not center.is_empty:
                warnings.append(
                    f"Invalid outline on lane {element.id_!r}, source geometry retained"
                )
                continue
            raise ValueError(f"Invalid geometry on element {element.id_!r}")
    _validate_relations(map_, warnings)
    _validate_rules(map_, interval)
    _validate_junctions(map_)
    return warnings


def _validate_relations(map_, warnings):
    for key, lane in map_.lanes.items():
        for relation, inverse in zip(
            RELATIONS, ("successors", "predecessors", "right_neighbors", "left_neighbors")
        ):
            for peer in getattr(lane, relation):
                if peer not in map_.lanes:
                    raise ValueError(f"Lane {key!r} references missing lane {peer!r}")
                # Opposite travel directions can put a shared divider on the same side.
                if relation in ("left_neighbors", "right_neighbors") and key in getattr(
                    map_.lanes[peer], relation
                ):
                    continue
                if key not in getattr(map_.lanes[peer], inverse):
                    warnings.append(f"Asymmetric {relation} from {key!r} to {peer!r}")


def _validate_rules(map_, interval):
    for key, rule in map_.regulations.items():
        tags = rule.custom_tags or {}
        missing = (set(rule.nodes) - map_.nodes.keys()) | (
            (set(rule.ways) | set(rule.relations)) - map_.ids.keys()
        )
        lane_refs = set(tags.get("lane_ids", []))
        lane_refs.update(tags.get("lane_connector_ids", ()))
        missing.update(set(tags.get("traffic_light_ids", ())) - map_.regulations.keys())
        if "lane_id" in tags:
            lane_refs.add(tags["lane_id"])
        missing.update(lane_refs - map_.lanes.keys())
        if missing:
            raise ValueError(f"Rule {key!r} references missing map IDs {missing}")
        times = [entry["time_ms"] for entry in tags.get("states", [])]
        if any(not interval[0] <= t < interval[1] for t in times):
            raise ValueError(f"Out-of-window state in rule {key!r}")


def _validate_junctions(map_):
    if not map_.junctions:
        return
    movements = Movements(map_.lanes)
    pending = list(map_.junctions.values())
    while pending:
        junction = pending.pop()
        pending.extend(junction.connections.values())
        tags = junction.custom_tags or {}
        if "from_edge" in tags and not movements.has_sumo(tags):
            # Full NetXML maps retain the source records for U-turns whose
            # high-curvature internal lanes the parser intentionally omits.
            via = tags.get("via")
            if not (tags.get("dir") == "T" and via and via not in movements.via):
                raise ValueError(
                    f"Unresolved SUMO connection {junction.id_!r} from {tags['from_edge']!r} "
                    f"to {tags.get('to_edge')!r} via {via!r}"
                )
        for pair in junction.lane_links:
            if not movements.has_link(junction, pair):
                raise ValueError(f"Unresolved lane link {pair!r} in junction {junction.id_!r}")
