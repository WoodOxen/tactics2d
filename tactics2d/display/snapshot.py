# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Scene snapshot implementation for unified display backend."""

from __future__ import annotations

import dataclasses
import json
from typing import Any


@dataclasses.dataclass
class RoadElement:
    """Static road network element (lane, area, road line, junction, etc.).

    Attributes:
        id_: Unique identifier for this road element.
        shape: Geometry shape type ("polygon" | "line").
        geometry: Vertex coordinates in world space.
        type_: Semantic type ("lane" | "road" | "crosswalk" | "roadline" | "curbstone" | ...).
        subtype: Optional subtype (e.g. "driving", "parking", "sidewalk").
        color: Optional color hint or semantic color key.
        line_width: Stroke width for line elements.
        line_style: Line style ("solid" | "dashed" | "solid_dashed" | ...).
        z_order: Rendering z-order (higher = on top).
    """

    id_: str | int
    shape: str  # "polygon" | "line"
    geometry: list[tuple[float, float]]
    type_: str
    subtype: str | None = None
    color: str | None = None
    line_width: float = 1.0
    line_style: str | None = None
    z_order: int = 1


@dataclasses.dataclass
class ParticipantElement:
    """Dynamic traffic participant (vehicle, cyclist, pedestrian).

    Attributes:
        id_: Unique identifier.
        shape: Geometry shape type ("polygon" | "circle").
        geometry: Footprint vertices in local coordinates relative to the participant.
        position: World position (x, y).
        rotation: Heading angle in radians.
        type_: Entity type ("vehicle" | "cyclist" | "pedestrian").
        color: Optional color hint or semantic color key.
        velocity: Optional velocity vector (vx, vy) in m/s.
        length: Vehicle length in meters.
        width: Vehicle width in meters.
        radius: Circle radius in meters.
    """

    id_: str | int
    shape: str  # "polygon" | "circle"
    geometry: list[tuple[float, float]]
    position: tuple[float, float]
    rotation: float
    type_: str
    color: str | None = None
    velocity: tuple[float, float] | None = None
    length: float | None = None
    width: float | None = None
    radius: float | None = None


@dataclasses.dataclass
class PointCloudElement:
    """Point cloud data from LiDAR or depth sensor.

    Attributes:
        id_: Unique identifier.
        points: Point coordinates (Nx2), in world or sensor-local space.
        color: Point color.
        point_size: Point rendering size.
        alpha: Point opacity.
        coordinate_frame: "world" or "sensor".
    """

    id_: str | int
    points: list[tuple[float, float]]
    color: str = "red"
    point_size: float = 2.0
    alpha: float = 0.8
    coordinate_frame: str = "world"


@dataclasses.dataclass
class TrafficLightState:
    """Traffic light signal state.

    Attributes:
        id_: Unique identifier.
        position: World position.
        state: Signal state ("red" | "yellow" | "green" | "red_yellow" | "off").
        heading: Optional heading of the signal head.
    """

    id_: str | int
    position: tuple[float, float]
    state: str  # "red" | "yellow" | "green" | "red_yellow" | "off"
    heading: float | None = None


@dataclasses.dataclass
class CameraMetadata:
    """Sensor / camera metadata that controls the viewport.

    Attributes:
        id_: Unique identifier.
        position: Camera world position (x, y).
        yaw: Camera yaw angle in radians.
        perception_range: Maximum detection distance in meters.
        viewport_aspect: Viewport aspect ratio (width / height).
    """

    id_: str
    position: tuple[float, float]
    yaw: float
    perception_range: float | tuple[float, float, float, float]
    viewport_aspect: float = 16.0 / 9.0


@dataclasses.dataclass
class SceneSnapshot:
    """Unified scene snapshot consumed by all display backends.

    This dataclass holds a complete description of a single simulation frame.
    It does **not** reference any env / simulator internal objects (Map,
    Participant, Trajectory, State, shapely geometries).  All geometry data
    is stored as plain Python lists and tuples, making it JSON-serializable.

    The snapshot supports both **full-state** (all elements present) and
    **incremental** (only changed elements with removal lists) modes.
    """

    version: str = "1.0"
    """Schema version string for frontend/backend compatibility."""

    frame: int = 0
    """Frame index (simulation step count)."""

    timestamp_ms: int | None = None
    """Millisecond timestamp of this frame (dataset time)."""

    scene_name: str | None = None
    """Human-readable scene / recording name."""

    road_elements: dict[str | int, RoadElement] = dataclasses.field(default_factory=dict)
    """All visible road network elements, keyed by id."""

    road_ids_to_remove: list[str | int] = dataclasses.field(default_factory=list)
    """Road element ids that should be removed (incremental update)."""

    participants: dict[str | int, ParticipantElement] = dataclasses.field(default_factory=dict)
    """All visible participants, keyed by id."""

    participant_ids_to_create: list[str | int] = dataclasses.field(default_factory=list)
    """Participant ids that are new in this frame (incremental create)."""

    participant_ids_to_remove: list[str | int] = dataclasses.field(default_factory=list)
    """Participant ids that should be removed (incremental update)."""

    point_clouds: list[PointCloudElement] = dataclasses.field(default_factory=list)
    """Point clouds (replaced fully each frame)."""

    traffic_lights: dict[str | int, TrafficLightState] = dataclasses.field(default_factory=dict)
    """Traffic light states, keyed by id."""

    cameras: list[CameraMetadata] = dataclasses.field(default_factory=list)
    """Camera / sensor metadata controlling viewports."""

    ego_participant_id: str | int | None = None
    """Ego participant id (used for highlighting)."""

    debug_overlays: dict[str, Any] = dataclasses.field(default_factory=dict)
    """Optional debug visualisation data."""

    extra: dict[str, Any] = dataclasses.field(default_factory=dict)
    """Arbitrary extension metadata."""

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-safe dictionary (for browser frontend HTTP transport)."""
        return json.loads(self.to_json())

    def to_json(self) -> str:
        """Serialize to a JSON string (for WebSocket transport)."""
        data = dataclasses.asdict(self)
        for participant in data["participants"].values():
            if participant["radius"] is None:
                del participant["radius"]
        # JSON object keys cannot distinguish 1 from "1". Keep ordinary keys
        # unchanged, using the typed id_ field for lossless reconstruction.
        for name in ("road_elements", "participants", "traffic_lights"):
            items = data[name]
            for key in list(items):
                if not isinstance(key, str) and str(key) in items:
                    alias = f"#{key}"
                    while alias in items:
                        alias = "#" + alias
                    items[alias] = items.pop(key)
        return json.dumps(data, default=str)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SceneSnapshot:
        """Deserialize from a dictionary (for testing / replay)."""

        def _dict_to_typed(obj, cls_type):
            if isinstance(obj, dict) and not isinstance(obj, cls_type):
                field_set = {f.name for f in dataclasses.fields(cls_type)}
                filtered = {k: v for k, v in obj.items() if k in field_set}
                for name in ("position", "velocity", "perception_range"):
                    if isinstance(filtered.get(name), list):
                        filtered[name] = tuple(filtered[name])
                for name in ("geometry", "points"):
                    if name in filtered:
                        filtered[name] = [tuple(point) for point in filtered[name]]
                return cls_type(**filtered)
            return obj

        def _elements(name, element_type):
            elements = (_dict_to_typed(item, element_type) for item in data.get(name, {}).values())
            return {element.id_: element for element in elements}

        road_elements = _elements("road_elements", RoadElement)
        participants = _elements("participants", ParticipantElement)
        traffic_lights = _elements("traffic_lights", TrafficLightState)
        point_clouds = [
            _dict_to_typed(pc, PointCloudElement) for pc in data.get("point_clouds", [])
        ]
        cameras = [_dict_to_typed(c, CameraMetadata) for c in data.get("cameras", [])]

        return cls(
            version=data.get("version", "1.0"),
            frame=data.get("frame", 0),
            timestamp_ms=data.get("timestamp_ms"),
            scene_name=data.get("scene_name"),
            road_elements=road_elements,
            road_ids_to_remove=data.get("road_ids_to_remove", []),
            participants=participants,
            participant_ids_to_create=data.get("participant_ids_to_create", []),
            participant_ids_to_remove=data.get("participant_ids_to_remove", []),
            point_clouds=point_clouds,
            traffic_lights=traffic_lights,
            cameras=cameras,
            ego_participant_id=data.get("ego_participant_id"),
            debug_overlays=data.get("debug_overlays", {}),
            extra=data.get("extra", {}),
        )

    def _geometry_data(self) -> dict[str, Any]:
        """Build local participant shapes and world map data for the native renderers."""
        # Build road_elements
        road_elements = []
        for road_id, re in self.road_elements.items():
            if not re.geometry:
                continue
            element = {
                "id": road_id,
                "shape": re.shape,
                "type": re.type_,
                "geometry": re.geometry,
                "color": re.color or re.type_,
                "line_width": re.line_width,
            }
            if re.line_style:
                element["line_style"] = re.line_style
            road_elements.append(element)

        # Build participants
        participants = []
        for pid, pe in self.participants.items():
            participant = {
                "id": pid,
                "shape": pe.shape,
                "type": pe.type_,
                "geometry": pe.geometry,
                "position": list(pe.position),
                "rotation": pe.rotation,
                "color": pe.color or pe.type_,
                "line_width": 1.0,
            }
            if pe.shape == "circle":
                participant["radius"] = pe.radius if pe.radius is not None else 0.5
            elif len(pe.geometry) < 3:
                continue
            participants.append(participant)

        # Build point clouds
        point_clouds = []
        for pc in self.point_clouds:
            point_clouds.append(
                {
                    "id": pc.id_,
                    "points": pc.points,
                    "color": pc.color,
                    "point_size": pc.point_size,
                    "alpha": pc.alpha,
                    "type": "lidar_point_cloud",
                }
            )

        # Camera position
        sensor_position = [0.0, 0.0]
        sensor_yaw = 0.0
        perception_range = None
        if self.cameras:
            cam = self.cameras[0]
            sensor_position = list(cam.position)
            sensor_yaw = cam.yaw
            perception_range = cam.perception_range

        return {
            "metadata": {
                "sensor_position": sensor_position,
                "sensor_yaw": sensor_yaw,
                "perception_range": perception_range,
            },
            "map_data": {
                "road_id_to_remove": self.road_ids_to_remove,
                "road_elements": road_elements,
            },
            "participant_data": {
                "participant_id_to_create": self.participant_ids_to_create
                or list(self.participants),
                "participant_id_to_remove": self.participant_ids_to_remove,
                "participants": participants,
                "point_clouds": point_clouds,
            },
        }
