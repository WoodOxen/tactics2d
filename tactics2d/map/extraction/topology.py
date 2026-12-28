# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Retain directed movements and separate cropped lane relations."""

from copy import copy, deepcopy

from tactics2d.map.query import SemanticMapQuery

from .clipping import lane_shape

RELATIONS = ("predecessors", "successors", "left_neighbors", "right_neighbors")


LANE_LISTS = ("lane_ids", "incoming_lanes", "inside_lanes", "outgoing_lanes")


def road_lane(lane):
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
            origin = road_lane(lane)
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
        target = road_lane(peer)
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
        for name in LANE_LISTS:
            if name in tags:
                local.custom_tags[name] = [i for i in tags[name] if i in self.lanes]
                spatial |= bool(local.custom_tags[name])
        return local if spatial or local.connections or local.lane_links else None


def _shares_divider(lane, relation, peer):
    side = lane.left_side if relation == "left_neighbors" else lane.right_side
    if side is None:
        side = lane_shape(lane).boundary
    # Opposing traffic can share the same side. Ignore point contacts and snap
    # roundoff from independent cuts to a sub-micrometre grid in map coordinates.
    sides = (peer.left_side, peer.right_side)
    if peer.left_side is None or peer.right_side is None:
        sides = (lane_shape(peer).boundary,)
    if any(side.intersection(other, grid_size=1e-7).length > 0 for other in sides):
        return True

    # SUMO declares neighbors by index. Its independently offset boundaries can
    # differ by a coordinate rounding unit (one centimetre) or cross at a curve
    # vertex without sharing a segment. Flat ends exclude point-only endpoint
    # contacts and gaps along the direction of travel.
    tags, other_tags = lane.custom_tags or {}, peer.custom_tags or {}
    if (
        "sumo_edge_id" in tags
        and tags["sumo_edge_id"] == other_tags.get("sumo_edge_id")
        and abs(tags["sumo_lane_index"] - other_tags["sumo_lane_index"]) == 1
    ):
        divider = peer.right_side if relation == "left_neighbors" else peer.left_side
        if divider is not None:
            return (
                side.intersection(divider.buffer(0.01, cap_style="flat")).length > 0
                and divider.intersection(side.buffer(0.01, cap_style="flat")).length > 0
            )
    return False


def separate_links(result, source, cuts=()):
    """Detach unusable links and retain any access inherited across their endpoints."""
    query = SemanticMapQuery(source)
    external = {}
    clipped = {key for key, _ in cuts}
    # Subtracting a dict_keys view scans the entire map for every lane.
    retained = set(result.lanes)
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
                if (
                    rel in ("predecessors", "successors")
                    and lane.subtype == "lane_connector"
                    and lane.inferred_participants is None
                ):
                    lane.inferred_participants = query.inherited_participants(key)
                setattr(lane, rel, values - removed)
    return external
