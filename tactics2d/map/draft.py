# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Composable map construction results."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Iterable, Literal, Mapping

import numpy as np

from .element import Map
from .element.lane import link_lanes


@dataclass(frozen=True)
class _Interface:
    point: tuple[float, float]
    heading: float
    lane_count: int
    lane_width: float
    speed_limit: float
    flow: Literal["in", "out"]
    lane_groups: tuple[tuple[str, ...], ...]

    @property
    def lane_ids(self) -> tuple[str, ...]:
        return tuple(lane_id for group in self.lane_groups for lane_id in group)

    def remap(self, mapping: dict[str, str]) -> _Interface:
        return _Interface(
            point=self.point,
            heading=self.heading,
            lane_count=self.lane_count,
            lane_width=self.lane_width,
            speed_limit=self.speed_limit,
            flow=self.flow,
            lane_groups=tuple(
                tuple(mapping.get(str(lane_id), str(lane_id)) for lane_id in group)
                for group in self.lane_groups
            ),
        )


def _identifier_mapping(draft: DraftMap, prefix: str) -> dict[str, str]:
    return {str(identifier): f"{prefix}{identifier}" for identifier in draft.ids}


def _remap_lane(lane, mapping: dict[str, str]):
    lane.id_ = mapping[str(lane.id_)]
    lane.predecessors = {mapping.get(str(value), str(value)) for value in lane.predecessors}
    lane.successors = {mapping.get(str(value), str(value)) for value in lane.successors}
    lane.left_neighbors = {mapping.get(str(value), str(value)) for value in lane.left_neighbors}
    lane.right_neighbors = {mapping.get(str(value), str(value)) for value in lane.right_neighbors}
    lane.line_ids = {
        side: [mapping.get(str(value), str(value)) for value in values]
        for side, values in lane.line_ids.items()
    }
    lane.regulatory_ids = {mapping.get(str(value), str(value)) for value in lane.regulatory_ids}


def _remap_junction(junction, mapping: dict[str, str]) -> None:
    old_id = str(junction.id_)
    junction.id_ = mapping[old_id]
    junction.incoming_road = mapping.get(str(junction.incoming_road), junction.incoming_road)
    junction.connecting_road = mapping.get(str(junction.connecting_road), junction.connecting_road)
    junction.lane_links = [
        (mapping.get(str(start), str(start)), mapping.get(str(end), str(end)))
        for start, end in junction.lane_links
    ]
    connections = {}
    for connection in junction.connections.values():
        _remap_junction(connection, mapping)
        connections[connection.id_] = connection
    junction.connections = connections


def _copy_elements(source: DraftMap, target: Map, prefix: str) -> dict[str, str]:
    mapping = _identifier_mapping(source, prefix)
    conflicts = sorted(set(mapping.values()) & set(target.ids))
    if conflicts:
        raise KeyError(f"Map element ids already exist: {conflicts[:3]}")

    for node in deepcopy(list(source.nodes.values())):
        node.id_ = mapping[str(node.id_)]
        target.add_node(node)
    for roadline in deepcopy(list(source.roadlines.values())):
        roadline.id_ = mapping[str(roadline.id_)]
        target.add_roadline(roadline)
    for lane in deepcopy(list(source.lanes.values())):
        _remap_lane(lane, mapping)
        target.add_lane(lane)
    for area in deepcopy(list(source.areas.values())):
        area.id_ = mapping[str(area.id_)]
        area.line_ids = {
            side: [mapping.get(str(value), str(value)) for value in values]
            for side, values in area.line_ids.items()
        }
        area.regulatory_ids = {mapping.get(str(value), str(value)) for value in area.regulatory_ids}
        target.add_area(area)
    for junction in deepcopy(list(source.junctions.values())):
        _remap_junction(junction, mapping)
        target.add_junction(junction)
    for regulatory in deepcopy(list(source.regulations.values())):
        regulatory.id_ = mapping[str(regulatory.id_)]
        regulatory.relations = {
            mapping.get(str(value), str(value)): role
            for value, role in regulatory.relations.items()
        }
        regulatory.ways = {
            mapping.get(str(value), str(value)): role for value, role in regulatory.ways.items()
        }
        regulatory.nodes = {
            mapping.get(str(value), str(value)): role for value, role in regulatory.nodes.items()
        }
        target.add_regulatory(regulatory)
    return mapping


class DraftMap(Map):
    """Map fragment with named lane interfaces for composition."""

    def __init__(self, name: str = None, scenario_type: str = None, country: str = None):
        super().__init__(name=name, scenario_type=scenario_type, country=country)
        self._interfaces: dict[str, _Interface] = {}
        self.next_id = 0

    def _update_boundary_with_element(self, element):
        """Defer boundary work until a draft boundary is first requested."""
        if self._min_x is not None:
            super()._update_boundary_with_element(element)

    def copy(self) -> DraftMap:
        """Return an independently editable draft with the same elements and interfaces."""
        # The tree and its lookup keys refer to geometry objects in this draft.
        draft = deepcopy(self, {id(self._spatial_index): None})
        draft._spatial_index_dirty = True
        return draft

    @property
    def interface_names(self) -> tuple[str, ...]:
        """Return interface names in insertion order."""
        return tuple(self._interfaces)

    def add_interface(
        self,
        name: str,
        *,
        point,
        heading: float,
        lane_count: int,
        lane_width: float,
        speed_limit: float,
        flow: Literal["in", "out"],
        lane_groups,
    ) -> None:
        groups = tuple(tuple(str(value) for value in group) for group in lane_groups)
        if len(groups) != int(lane_count):
            raise ValueError(f"Interface {name!r} has {len(groups)} groups for {lane_count} lanes")
        point = np.asarray(point, dtype=float)
        if point.shape != (2,):
            raise ValueError("Interface point must have shape (2,)")
        self._interfaces[name] = _Interface(
            point=(float(point[0]), float(point[1])),
            heading=float(heading),
            lane_count=int(lane_count),
            lane_width=float(lane_width),
            speed_limit=float(speed_limit),
            flow=flow,
            lane_groups=groups,
        )

    @classmethod
    def from_elements(
        cls,
        *,
        lanes: Iterable = (),
        roadlines: Iterable = (),
        junctions: Iterable = (),
        areas: Iterable = (),
        interfaces: Mapping[str, Mapping] = None,
        next_id: int = 0,
    ) -> DraftMap:
        """Create a draft from generated elements and named interfaces."""
        draft = cls()
        for roadline in roadlines:
            draft.add_roadline(roadline)
        for lane in lanes:
            draft.add_lane(lane)
        for junction in junctions:
            draft.add_junction(junction)
        for area in areas:
            draft.add_area(area)
        for name, values in (interfaces or {}).items():
            draft.add_interface(name, **values)
        draft.next_id = int(next_id)
        return draft

    def interface(self, name: str) -> _Interface:
        """Return the immutable cross-section registered under ``name``."""
        return self._interfaces[name]

    def expose(self, interface: str, *, name: str) -> None:
        """Expose an included interface under an assembly-level name."""
        if name in self._interfaces:
            raise KeyError(f"Draft interface already exists: {name}")
        self._interfaces[name] = self.interface(interface)

    def include(self, draft: DraftMap, *, namespace: str) -> None:
        """Copy a draft into this draft under an interface namespace."""
        if not namespace:
            raise ValueError("Draft namespace must be nonempty")
        interface_prefix = f"{namespace}."
        collisions = set(self._interfaces) & {
            f"{interface_prefix}{name}" for name in draft.interface_names
        }
        if collisions:
            raise KeyError(f"Draft interfaces already exist: {sorted(collisions)}")
        mapping = _copy_elements(draft, self, f"{namespace}_")
        for name, interface in draft._interfaces.items():
            self._interfaces[f"{interface_prefix}{name}"] = interface.remap(mapping)

    def connect(self, output: str, input_: str) -> int:
        """Connect two geometrically coincident named interfaces."""
        source = self.interface(output)
        target = self.interface(input_)
        if source.flow != "out" or target.flow != "in":
            raise ValueError("Interface connection requires output followed by input")
        if source.lane_count != target.lane_count:
            raise ValueError("Interface lane counts differ; insert a lane adapter")
        if not np.allclose(source.point, target.point, atol=1e-3, rtol=0.0):
            raise ValueError("Interface points differ; insert a connecting road segment")
        heading_gap = np.arctan2(
            np.sin(source.heading - target.heading), np.cos(source.heading - target.heading)
        )
        if abs(heading_gap) > np.deg2rad(1.0):
            raise ValueError("Interface headings differ; insert a connecting road segment")
        if not np.isclose(source.lane_width, target.lane_width, atol=1e-3, rtol=0.0):
            raise ValueError("Interface lane widths differ; insert a lane adapter")

        linked = 0
        for source_group, target_group in zip(source.lane_groups, target.lane_groups):
            source_centers = [
                np.asarray(self.lanes[lane_id].centerline().coords[-1], dtype=float)
                for lane_id in source_group
            ]
            target_centers = [
                np.asarray(self.lanes[lane_id].centerline().coords[0], dtype=float)
                for lane_id in target_group
            ]
            if not source_centers or not target_centers:
                continue
            if not np.allclose(
                np.mean(source_centers, axis=0),
                np.mean(target_centers, axis=0),
                atol=1e-3,
                rtol=0.0,
            ):
                raise ValueError("Interface lane centers differ; insert a connecting road segment")
            for source_id in source_group:
                for target_id in target_group:
                    if source_id == target_id:
                        continue
                    link_lanes(self.lanes[source_id], self.lanes[target_id])
                    linked += 1
        return linked

    def commit(self, target: Map, *, prefix: str = "") -> None:
        """Copy this completed draft into a map."""
        _copy_elements(self, target, prefix)
