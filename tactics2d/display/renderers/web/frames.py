# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Accumulate camera deltas independently of browser delivery and render rate."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class _SensorState:
    metadata: dict = field(default_factory=dict)
    roads: dict = field(default_factory=dict)
    participants: dict = field(default_factory=dict)

    def update(self, sensor: dict) -> None:
        fields = sensor.copy()
        roads = fields.pop("map_data", None) or {}
        actors = fields.pop("participant_data", None) or {}
        self.metadata.update(fields)

        for key in roads.get("road_id_to_remove", ()):
            self.roads.pop(key, None)
        for road in roads.get("road_elements", ()):
            self.roads[road["id"]] = road

        for key in actors.get("participant_id_to_remove", ()):
            self.participants.pop(key, None)
        for actor in actors.get("participants", ()):
            self.participants[actor["id"]] = actor

    def snapshot(self) -> dict:
        return {
            **self.metadata,
            "map_data": {"road_id_to_remove": [], "road_elements": list(self.roads.values())},
            "participant_data": {
                "participant_id_to_create": list(self.participants),
                "participant_id_to_remove": [],
                "participants": list(self.participants.values()),
            },
        }


class FrameState:
    """Keep the latest state of all streams and materialize full frames on demand."""

    def __init__(self):
        self._sensors = {}
        self._metadata = {}

    def update(self, payload: dict) -> None:
        """Apply one ordered update, including any sensor deletions."""
        if payload.get("replace_state"):
            self._sensors.clear()
            self._metadata.clear()
        fields = payload.copy()
        sensors = fields.pop("sensors", ())
        self._metadata.update(fields)
        for key in payload.get("sensor_id_to_remove", ()):
            self._sensors.pop(key, None)
        if payload.get("remove_missing_sensors", True):
            active = {sensor.get("id") for sensor in sensors}
            for key in self._sensors.keys() - active:
                del self._sensors[key]
        for sensor in sensors:
            key = sensor.get("id")
            if key is not None:
                if key not in self._sensors:
                    self._sensors[key] = _SensorState()
                self._sensors[key].update(sensor)

    def snapshot(self) -> dict:
        """Return a self-contained replacement, including unchanged sensors."""
        return {
            **self._metadata,
            "replace_state": True,
            "remove_missing_sensors": True,
            "sensor_id_to_remove": [],
            "sensors": [state.snapshot() for state in self._sensors.values()],
        }
