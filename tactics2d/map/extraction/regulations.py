# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Select regulatory members and retain applicable stop targets."""

from copy import deepcopy
from itertools import chain

from shapely.geometry import Point


def restriction_members(rule):
    """Return all required members of an OSM turn restriction."""
    if rule.type_ != "restriction":
        return set()
    tags = rule.custom_tags or {}
    return {key for role in ("froms", "tos", "vias") for key in tags.get(role, ())}


def lane_members(rule):
    """Yield references used for rule-to-lane lookup, including nuPlan connectors."""
    tags = rule.custom_tags or {}
    yield from rule.ways
    yield from rule.relations
    yield from tags.get("lane_ids", ())
    yield from tags.get("lane_connector_ids", ())
    if "lane_id" in tags:
        yield tags["lane_id"]


def local_rule(rule, interval):
    """Copy the rule and only the states inside the half-open millisecond interval."""
    states = (rule.custom_tags or {}).get("states")
    if interval is None or not states:
        return deepcopy(rule)
    selected = [s for s in states if interval[0] <= s["time_ms"] < interval[1]]
    return deepcopy(rule, {id(states): deepcopy(selected)})


def _retains_stop(original, lane, rule):
    # A traffic light's pole may be outside the ROI. Use each active stop point,
    # falling back to the static position exactly as Regulatory.stop_point_at does.
    states = (rule.custom_tags or {}).get("states") if rule.is_traffic_light() else None
    positions = (
        (state.get("stop_point", rule.position) for state in states) if states else (rule.position,)
    )
    points = {p if isinstance(p, Point) else tuple(p) for p in positions if p is not None}
    if not points:
        return True
    source = original.centerline()
    retained = lane.centerline()
    if source is None or retained is None or not source.is_simple:
        raise ValueError(f"Cannot locate stop on clipped lane {lane.id_!r}")
    start = source.project(Point(retained.coords[0]))
    end = source.project(Point(retained.coords[-1]))
    if end <= start:
        raise ValueError(f"Ambiguous stop interval on clipped lane {lane.id_!r}. Use select")
    inside = {start - 1e-7 <= source.project(Point(p)) <= end + 1e-7 for p in points}
    if len(inside) > 1:
        raise ValueError(f"Stop changes across clip boundary on lane {lane.id_!r}. Use select")
    return inside.pop()


def _bind_rule(rule, result, lines, rules, excluded):
    tags = rule.custom_tags or {}
    for name in ("lane_ids", "lane_connector_ids"):
        if name in tags:
            tags[name] = [i for i in tags[name] if i in result.lanes and i not in excluded]
    if "lane_id" in tags and (tags["lane_id"] not in result.lanes or tags["lane_id"] in excluded):
        tags.pop("lane_id")
    if "traffic_light_ids" in tags:
        tags["traffic_light_ids"] = [i for i in tags["traffic_light_ids"] if i in rules]
    if "crosswalk_ids" in tags:
        tags["crosswalk_ids"] = [i for i in tags["crosswalk_ids"] if i in result.areas]

    def retained(members):
        return {
            i: role
            for i, role in members.items()
            if i not in excluded and (i in result.ids or i in lines or i in rules)
        }

    rule.ways = retained(rule.ways)
    rule.relations = retained(rule.relations)


def add_rules(index, result, candidates, lines, nodes, cuts, interval, *, clip):
    """Resolve spatial and member references after the retained geometry is known."""
    source = index.source
    if not source.regulations:
        return
    rules = candidates & source.regulations.keys()
    for element in chain(result.lanes.values(), result.areas.values()):
        rules.update(element.regulatory_ids)
        rules.update(index.rules.get(element.id_, ()))
    required = rules.copy() if clip else None
    for member in chain(lines, nodes):
        rules.update(index.rules.get(member, ()))

    # Keep lights referenced by stop polygons even if their poles are outside.
    lights = {
        light
        for key in rules & source.regulations.keys()
        for light in (source.regulations[key].custom_tags or {}).get("traffic_light_ids", ())
        if light in source.regulations
    }
    rules.update(lights)
    clipped = {key for key, _ in cuts}
    for key, original in index.ordered(source.regulations, rules):
        # A partial restriction cannot unambiguously identify a turn.
        if any(
            i not in result.ids and i not in lines and i not in nodes
            for i in restriction_members(original)
        ):
            continue
        # A cropped marking can belong to a rule for a road outside the region.
        # Never attach an incomplete rule to a retained lane or area.
        roadlines = source.roadlines.keys() & original.ways.keys()
        if clip and not roadlines <= lines:
            if key in required or key in lights:
                raise ValueError(
                    f"Rule {key!r} requires roadlines {roadlines - lines} outside the clip. Use select"
                )
            continue
        rule = local_rule(original, interval)
        excluded = set()
        if clipped and (
            rule.is_stop_sign() or rule.is_traffic_light() or rule.subtype == "stop_line"
        ):
            for lane_id in clipped.intersection(lane_members(rule)):
                lane = result.lanes[lane_id]
                if not _retains_stop(source.lanes[lane_id], lane, rule):
                    excluded.add(lane_id)
                    lane.regulatory_ids.discard(key)
        if excluded and key not in lights and key not in candidates:
            if not any(i in result.lanes and i not in excluded for i in lane_members(rule)):
                continue
        nodes.update(rule.nodes)
        lines.update(roadlines)
        _bind_rule(rule, result, lines, rules, excluded)
        result.add_regulatory(rule)
