# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for BEVCamera and SingleLineLidar sensors."""

import math
import sys
from types import SimpleNamespace

import pytest
from shapely.geometry import Point

# Add project root to path
sys.path.append(".")
sys.path.append("..")

from tactics2d.dataset_parser.parse_argoverse2 import Argoverse2Parser
from tactics2d.display.renderers import MatplotlibRenderer
from tactics2d.display.sensor.camera import BEVCamera
from tactics2d.display.sensor.lidar import SingleLineLidar
from tactics2d.map.element import Map
from tactics2d.participant.element import Obstacle, Pedestrian, Vehicle
from tactics2d.participant.trajectory import State

# ------------------------------------------------------------------------------
# Shared Fixtures
# ------------------------------------------------------------------------------


@pytest.fixture(scope="session")
def sensor_test_data(trajectory_root):
    """Load all Argoverse tracks, including participants that enter later."""
    scenario = "0a0a2bb7-c4f4-44cd-958a-9ee15cb34aca"
    folder = trajectory_root / "Argoverse/train" / scenario
    if not folder.is_dir():
        pytest.skip(f"Argoverse sample is not installed under {folder}.")

    parser = Argoverse2Parser()
    map_ = parser.parse_map(f"log_map_archive_{scenario}.json", str(folder))
    tracks, (start, _) = parser.parse_trajectory(f"scenario_{scenario}.parquet", str(folder))

    # Assign numeric rendering IDs to every track, including the string ID "AV".
    participants = dict(enumerate(tracks.values()))
    for pid, participant in participants.items():
        participant.id_ = pid

    return SimpleNamespace(
        map_=map_,
        participants=participants,
        ids=list(participants),
        frame=start,
        ego_id=tracks["AV"].id_,
    )


def _update_sensor(sensor, scene, mode="fixed"):
    """Pass the full candidate list for both fixed and vehicle-mounted sensors."""
    position = heading = None
    if mode == "bound":
        sensor.bind_with(scene.ego_id)
        state = scene.participants[scene.ego_id].get_state(scene.frame)
        position, heading = Point(state.location), state.heading

    data, _, _ = sensor.update(
        scene.frame, scene.participants, scene.ids, position=position, heading=heading
    )
    return data


def _render_sensor_output(map_, geometry_data, output_path):
    """Render a sensor frame and check that the image was written."""
    x_min, x_max, y_min, y_max = map_.boundary
    renderer = MatplotlibRenderer(
        xlim=(x_min, x_max), ylim=(y_min, y_max), resolution=(1600, 1600), dpi=200, auto_scale=True
    )
    try:
        renderer.ax.set_facecolor("lightgray")
        renderer.update(geometry_data=geometry_data)
        renderer.save_single_frame(save_to=str(output_path))
        assert output_path.stat().st_size > 0
    finally:
        renderer.destroy()


@pytest.mark.sensor
@pytest.mark.integration
@pytest.mark.render
@pytest.mark.slow
@pytest.mark.private_data
class TestSensorBase:
    """Test the same scene with both sensors."""

    @pytest.mark.parametrize("offset_ms", [0, 100])
    def test_sensor_data_integrity(self, sensor_test_data, offset_ms):
        scene = sensor_test_data
        frame = scene.frame + offset_ms
        camera = BEVCamera(0, scene.map_)
        lidar = SingleLineLidar(1, scene.map_, perception_range=50.0)
        camera_data, _, _ = camera.update(frame, scene.participants, scene.ids)
        lidar_data, _, _ = lidar.update(frame, scene.participants, scene.ids)

        assert camera_data["frame"] == lidar_data["frame"] == frame
        assert camera_data["map_data"]["road_elements"]
        assert lidar_data["participant_data"]["point_clouds"][0]["points"]
        expected = {pid for pid, p in scene.participants.items() if frame in p.trajectory.frames}
        assert 0 < len(expected) < len(scene.ids)
        assert {
            item["id"]
            for item in camera_data["participant_data"]["participants"]
            if item["type"] != "heading_arrow"
        } == expected

    def test_sensor_binding_mechanism(self, sensor_test_data):
        scene = sensor_test_data
        camera = BEVCamera(2, scene.map_, perception_range=30.0)
        assert not camera.is_bound
        assert camera.bind_id is None

        data = _update_sensor(camera, scene, "bound")
        assert camera.is_bound
        assert camera.bind_id == scene.ego_id
        ego = scene.participants[scene.ego_id].get_state(scene.frame)
        assert data["metadata"]["sensor_position"] == Point(ego.location)
        assert data["metadata"]["sensor_yaw"] == ego.heading

        camera.bind_with(None)
        assert not camera.is_bound
        assert camera.bind_id is None


# ------------------------------------------------------------------------------
# BEVCamera Tests
# ------------------------------------------------------------------------------


@pytest.mark.sensor
def test_camera_tracks_participants_across_missing_frames():
    """Remove and restore a vehicle and its arrow around a gap."""
    map_ = Map()
    map_.set_boundary((-20, 20, -20, 20))
    camera = BEVCamera(0, map_)
    vehicle = Vehicle(1, length=4.0, width=2.0)
    vehicle.add_state(State(frame=0, x=1.0))
    vehicle.add_state(State(frame=200, x=3.0))
    pedestrian = Pedestrian(2)
    pedestrian.add_state(State(frame=100, y=5.0))
    participants = {1: vehicle, 2: pedestrian}

    _, _, visible = camera.update(0, participants, [1, 2])
    assert visible == {1, 1.5}

    data, _, visible = camera.update(100, participants, [1, 2], prev_participant_id_set=visible)
    changes = data["participant_data"]
    assert visible == {2}
    assert [item["id"] for item in changes["participants"]] == [2]
    assert set(changes["participant_id_to_remove"]) == {1, 1.5}
    assert changes["participant_id_to_create"] == [2]

    data, _, visible = camera.update(200, participants, [1, 2], prev_participant_id_set=visible)
    changes = data["participant_data"]
    assert visible == {1, 1.5}
    assert changes["participant_id_to_remove"] == [2]
    assert set(changes["participant_id_to_create"]) == {1, 1.5}
    assert [item["position"] for item in changes["participants"]] == [[3.0, 0.0], [3.0, 0.0]]


@pytest.mark.sensor
def test_camera_keeps_tokens_distinct_and_removes_inactive_geometry():
    map_ = Map()
    map_.set_boundary((-20, 20, -20, 20))
    camera = BEVCamera(0, map_)
    actors = {}
    for i, pid in enumerate((1, "1", "001", "AV", 2**53 + 1, -1)):
        vehicle = Vehicle(pid, length=4, width=2)
        for frame in (0, 80):
            vehicle.add_state(State(frame=frame, x=i, y=0, heading=0))
        actors[pid] = vehicle
    obstacle = Obstacle("parked", length=4, width=2, static_time_range=(0, 40))
    obstacle.add_state(State(frame=0, x=10, y=0, heading=0))
    actors[obstacle.id_] = obstacle

    data, _, first = camera.update(0, actors, list(actors))
    elements = data["participant_data"]["participants"]
    assert {1, 1.5} <= first
    assert len(first) == len(elements) == 13
    positions = {item["id"]: item["position"] for item in elements}

    data, _, visible = camera.update(40, actors, list(actors), prev_participant_id_set=first)
    remaining = data["participant_data"]["participants"]
    assert len(remaining) == 1
    assert remaining[0]["position"] == [10, 0]
    assert set(data["participant_data"]["participant_id_to_remove"]) == first - visible
    data, _, final = camera.update(
        80, actors, list(reversed(actors)), prev_participant_id_set=visible
    )
    assert final == first - visible
    assert set(data["participant_data"]["participant_id_to_remove"]) == visible
    assert set(data["participant_data"]["participant_id_to_create"]) == final
    for item in data["participant_data"]["participants"]:
        assert item["position"] == positions[item["id"]]
    assert all(pid == actor.id_ for pid, actor in actors.items())


@pytest.mark.sensor
def test_camera_uses_current_state_when_frame_is_none():
    """Keep current states visible and skip empty trajectories."""
    map_ = Map()
    map_.set_boundary((-20, 20, -20, 20))
    camera = BEVCamera(0, map_)
    pedestrian = Pedestrian(1)
    pedestrian.add_state(State(frame=100, x=1.0))
    participants = {1: pedestrian, 2: Vehicle(2)}

    _, _, visible = camera.update(None, participants, [1, 2])
    assert visible == {1}


@pytest.mark.sensor
@pytest.mark.integration
@pytest.mark.render
@pytest.mark.slow
@pytest.mark.private_data
class TestBEVCamera:
    """BEVCamera-specific tests."""

    @pytest.mark.parametrize(
        "mode, perception_range, filename",
        [
            ("fixed", None, "camera_fixed_position.png"),
            ("bound", 30.0, "camera_bound_to_participant.png"),
        ],
    )
    def test_camera_modes(self, runtime_dir, mode, perception_range, filename, sensor_test_data):
        scene = sensor_test_data
        camera = BEVCamera(3, scene.map_, perception_range=perception_range)
        data = _update_sensor(camera, scene, mode)

        assert camera.is_bound == (mode == "bound")
        assert data["map_data"]["road_elements"]
        assert data["map_data"]["road_id_to_remove"] == []
        changes = data["participant_data"]
        assert changes["participants"]
        assert set(changes["participant_id_to_create"]) == {
            item["id"] for item in changes["participants"]
        }
        assert changes["participant_id_to_remove"] == []
        _render_sensor_output(scene.map_, data, runtime_dir / filename)

    @pytest.mark.parametrize("range_val", [30.0, 50.0, 100.0])
    def test_camera_perception_range(self, range_val, sensor_test_data):
        camera = BEVCamera(5, sensor_test_data.map_, perception_range=range_val)
        data = _update_sensor(camera, sensor_test_data)
        assert data["metadata"]["perception_range"] == (range_val,) * 4


# ------------------------------------------------------------------------------
# SingleLineLidar Tests
# ------------------------------------------------------------------------------


@pytest.mark.sensor
def test_lidar_skips_participants_without_a_state():
    """Scan only obstacles present at the requested timestamp."""
    map_ = Map()
    map_.set_boundary((-20, 20, -20, 20))
    lidar = SingleLineLidar(0, map_, perception_range=15.0, freq_detect=80.0)
    near = Vehicle(1, length=4.0, width=2.0)
    far = Vehicle(2, length=4.0, width=2.0)
    near.add_state(State(frame=0, x=5.0))
    far.add_state(State(frame=100, x=10.0))
    participants = {1: near, 2: far}

    lidar.update(0, participants, [1, 2])
    assert lidar.get_observation()[0] == pytest.approx(3.0)
    lidar.update(100, participants, [1, 2])
    assert lidar.get_observation()[0] == pytest.approx(8.0)


@pytest.mark.sensor
@pytest.mark.integration
@pytest.mark.render
@pytest.mark.slow
@pytest.mark.private_data
class TestSingleLineLidar:
    """SingleLineLidar-specific tests."""

    @pytest.mark.parametrize(
        "mode, filename",
        [("fixed", "lidar_fixed_position.png"), ("bound", "lidar_bound_to_participant.png")],
    )
    def test_lidar_modes(self, runtime_dir, mode, filename, sensor_test_data):
        scene = sensor_test_data
        lidar = SingleLineLidar(6, scene.map_, perception_range=50.0)
        data = _update_sensor(lidar, scene, mode)

        assert lidar.is_bound == (mode == "bound")
        assert data["participant_data"]["point_clouds"]
        _render_sensor_output(scene.map_, data, runtime_dir / filename)

    def test_lidar_point_cloud_generation(self, sensor_test_data):
        lidar = SingleLineLidar(8, sensor_test_data.map_, perception_range=50.0)
        data = _update_sensor(lidar, sensor_test_data)
        points = data["participant_data"]["point_clouds"][0]["points"]
        position = data["metadata"]["sensor_position"]

        assert points
        for x, y in points:
            assert math.hypot(x - position.x, y - position.y) <= lidar.max_perception_distance

    @pytest.mark.parametrize("freq_scan", [5.0, 10.0, 20.0])
    def test_lidar_scan_frequency(self, freq_scan, sensor_test_data):
        lidar = SingleLineLidar(
            9, sensor_test_data.map_, perception_range=50.0, freq_scan=freq_scan
        )
        _update_sensor(lidar, sensor_test_data)
        assert lidar.freq_scan == freq_scan
        assert len(lidar.get_observation()) == int(lidar.freq_detect / freq_scan)


# ------------------------------------------------------------------------------
# Main execution
# ------------------------------------------------------------------------------

if __name__ == "__main__":
    pytest.main([__file__, "-v", "-m", "sensor"])
