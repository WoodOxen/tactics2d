# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Camera geometry shared by the browser views of a recorded scenario."""

from __future__ import annotations

from numbers import Integral

from tactics2d.participant.element import Cyclist, Pedestrian, Vehicle

from ...sensor import BEVCamera


class _RecordingCamera(BEVCamera):
    """Keep the geometry in world coordinates and let both browser views crop it."""

    def __init__(self, scenario):
        super().__init__(0, scenario.map_)
        self._actors = scenario.participants
        self._targets = set(scenario.target_ids)
        self._ego = scenario.ego_id
        self._previous = set()
        # Allocate before seeking so IDs do not depend on which tracks are present.
        self._sources = {}
        for pid, actor in self._actors.items():
            key = self._participant_element_id(pid)
            self._sources[key] = pid
            if isinstance(actor, (Vehicle, Cyclist)):
                self._sources[key + 0.5] = pid

    def _geometry(self, stamp):
        """Return one shared update, with a complete map on the first requested frame."""
        roads = self._get_map_elements(set())[0] if not self._previous else None
        data, self._previous = self._get_participants(
            stamp, self._actors, list(self._actors), self._previous
        )
        # A seek or a missed exit must not leave a stale actor in the browser.
        data["participant_id_to_remove"] = sorted(self._sources.keys() - self._previous)
        for element in data["participants"]:
            pid = self._sources[element["id"]]
            element["source_id"] = int(pid) if isinstance(pid, Integral) else pid
            if element["type"] == "heading_arrow":
                continue
            actor = self._actors[pid]
            if isinstance(actor, Vehicle):
                element["type"] = "vehicle"
            elif isinstance(actor, Cyclist):
                element["type"] = "cyclist"
            elif isinstance(actor, Pedestrian):
                element["type"] = "pedestrian"
            if pid == self._ego:
                element["color"] = "vehicle"
            elif pid in self._targets:
                element["color"] = "yellow"
            elif not isinstance(actor, Pedestrian):
                element["color"] = "light-gray"
            element["velocity"] = actor.get_state(stamp).velocity
        return {"map_data": roads, "participant_data": data}
