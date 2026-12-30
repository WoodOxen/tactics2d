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
        self._participants_by_id = scenario.participants
        self._targets = set(scenario.target_ids)
        self._ego = scenario.ego_id
        self._previous = set()
        # Allocate before seeking so IDs do not depend on which tracks are present.
        self._sources = {}
        for pid, participant in self._participants_by_id.items():
            key = self._participant_element_id(pid)
            self._sources[key] = pid
            if isinstance(participant, (Vehicle, Cyclist)):
                self._sources[key + 0.5] = pid

    def _geometry(self, stamp):
        """Return one shared update, with a complete map on the first requested frame."""
        roads = self._get_map_elements(set())[0] if not self._previous else None
        data, self._previous = self._get_participants(
            stamp, self._participants_by_id, list(self._participants_by_id), self._previous
        )
        # A seek or a missed exit must not leave a stale participant in the browser.
        data["participant_id_to_remove"] = sorted(self._sources.keys() - self._previous)
        for element in data["participants"]:
            pid = self._sources[element["id"]]
            element["source_id"] = int(pid) if isinstance(pid, Integral) else pid
            if element["type"] == "heading_arrow":
                continue
            participant = self._participants_by_id[pid]
            if isinstance(participant, Vehicle):
                element["type"] = "vehicle"
            elif isinstance(participant, Cyclist):
                element["type"] = "cyclist"
            elif isinstance(participant, Pedestrian):
                element["type"] = "pedestrian"
            if pid == self._ego:
                element["color"] = "vehicle"
            elif pid in self._targets:
                element["color"] = "yellow"
            elif not isinstance(participant, Pedestrian):
                element["color"] = "light-gray"
            element["velocity"] = participant.get_state(stamp).velocity
        return {"map_data": roads, "participant_data": data}
