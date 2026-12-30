# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for BEVCamera and SingleLineLidar sensors."""

import math
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from shapely.geometry import Point, box

from tactics2d.dataset_parser.parse_argoverse2 import Argoverse2Parser
from tactics2d.display.renderers import MatplotlibRenderer
from tactics2d.display.sensor.camera import BEVCamera
from tactics2d.display.sensor.lidar import SingleLineLidar
from tactics2d.map.element import Area, Map
from tactics2d.participant.element import Obstacle, Pedestrian, Vehicle
from tactics2d.participant.trajectory import State

pytestmark = pytest.mark.sensor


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


def _render_sensor_output(map_, geometry_data, output_path, expected_return=None):
    """Render a sensor frame and check that the image was written."""
    x_min, x_max, y_min, y_max = map_.boundary
    renderer = MatplotlibRenderer(
        xlim=(x_min, x_max), ylim=(y_min, y_max), resolution=(320, 320), dpi=100, auto_scale=True
    )
    try:
        renderer.ax.set_facecolor("lightgray")
        renderer.update(geometry_data=geometry_data)
        renderer.save_single_frame(save_to=str(output_path))
        with Image.open(output_path) as frame:
            assert frame.format == "PNG"
            if geometry_data["participant_data"].get("point_clouds"):
                pixels = np.asarray(frame)
                rows, cols = np.nonzero(pixels[:, :, 0] > pixels[:, :, 1])
                assert len(rows), "Missing red LiDAR points"
                if expected_return is not None:
                    # Matplotlib measures y from the bottom. PNG rows start at the top.
                    x, y = renderer.ax.transData.transform(expected_return)
                    assert cols.mean() + 0.5 == pytest.approx(x, abs=1)
                    assert frame.height - rows.mean() - 0.5 == pytest.approx(y, abs=1)
            else:
                assert any(low < high for low, high in frame.getextrema()[:3])
    finally:
        renderer.destroy()


@pytest.mark.integration
@pytest.mark.render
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


@pytest.fixture
def camera():
    map_ = Map()
    map_.add_area(Area("road", box(-20, -20, 20, 20), subtype="road"))
    return BEVCamera(0, map_)


def test_camera_estimates_missing_dimensions_only_for_display(camera):
    actor = Vehicle("ego", length=5)
    actor.add_state(State(840, x=1, y=1, heading=math.pi / 2))
    data, _, _ = camera.update(840, {"ego": actor}, ["ego"])
    body, arrow = data["participant_data"]["participants"]
    assert np.ptp(body["geometry"], axis=0) == pytest.approx((5, 1.9))
    assert body["rotation"] == arrow["rotation"] == math.pi / 2
    assert body["position"] == arrow["position"] == [1, 1]
    assert actor.geometry is None and actor.width is None and actor.length == 5


def test_camera_tracks_participants_across_missing_frames(camera):
    """Remove and restore a vehicle and its arrow around a gap."""
    vehicle = Vehicle(1, length=4.0, width=2.0)
    vehicle.add_state(State(frame=0, x=1.0))
    vehicle.add_state(State(frame=200, x=3.0))
    pedestrian = Pedestrian(2)
    pedestrian.add_state(State(frame=100, y=5.0))
    participants = {1: vehicle, 2: pedestrian}

    data, roads, visible = camera.update(0, participants, [1, 2])
    (road,) = data["map_data"]["road_elements"]
    assert road["type"] == "road" and roads == {road["id"]}
    assert visible == {1, 1.5}

    data, roads, visible = camera.update(100, participants, [1, 2], roads, visible)
    assert not data["map_data"]["road_elements"] and not data["map_data"]["road_id_to_remove"]
    changes = data["participant_data"]
    assert visible == {2}
    assert [item["id"] for item in changes["participants"]] == [2]
    assert set(changes["participant_id_to_remove"]) == {1, 1.5}
    assert changes["participant_id_to_create"] == [2]

    data, _, visible = camera.update(200, participants, [1, 2], roads, visible)
    changes = data["participant_data"]
    assert visible == {1, 1.5}
    assert changes["participant_id_to_remove"] == [2]
    assert set(changes["participant_id_to_create"]) == {1, 1.5}
    assert [item["position"] for item in changes["participants"]] == [[3.0, 0.0], [3.0, 0.0]]


def test_camera_tracks_mixed_ids_across_frames(camera):
    participants = {}
    for i, pid in enumerate((1, "1", "001", "AV", 2**53 + 1, -1)):
        vehicle = Vehicle(pid, length=4, width=2)
        for frame in (0, 80):
            vehicle.add_state(State(frame=frame, x=i, y=0, heading=0))
        participants[pid] = vehicle
    obstacle = Obstacle("parked", length=4, width=2, static_time_range=(0, 40))
    obstacle.add_state(State(frame=0, x=10, y=0, heading=0))
    participants[obstacle.id_] = obstacle

    data, _, first = camera.update(0, participants, list(participants))
    elements = data["participant_data"]["participants"]
    assert {1, 1.5} <= first
    assert len(first) == len(elements) == 13
    positions = {item["id"]: item["position"] for item in elements}

    data, _, visible = camera.update(
        40, participants, list(participants), prev_participant_id_set=first
    )
    remaining = data["participant_data"]["participants"]
    assert len(remaining) == 1
    assert remaining[0]["position"] == [10, 0]
    assert set(data["participant_data"]["participant_id_to_remove"]) == first - visible
    data, _, final = camera.update(
        80, participants, list(reversed(participants)), prev_participant_id_set=visible
    )
    assert final == first - visible
    assert set(data["participant_data"]["participant_id_to_remove"]) == visible
    assert set(data["participant_data"]["participant_id_to_create"]) == final
    for item in data["participant_data"]["participants"]:
        assert item["position"] == positions[item["id"]]
    assert all(pid == actor.id_ for pid, actor in participants.items())


def test_camera_uses_current_state_when_frame_is_none(camera):
    """Keep current states visible and skip empty trajectories."""
    pedestrian = Pedestrian(1)
    pedestrian.add_state(State(frame=100, x=1.0))
    participants = {1: pedestrian, 2: Vehicle(2)}

    _, _, visible = camera.update(None, participants, [1, 2])
    assert visible == {1}


@pytest.mark.integration
@pytest.mark.render
@pytest.mark.private_data
class TestBEVCamera:
    """BEVCamera-specific tests."""

    @pytest.mark.parametrize("mode, perception_range", [("fixed", None), ("bound", 30.0)])
    def test_camera_modes(self, tmp_path, mode, perception_range, sensor_test_data):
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
        _render_sensor_output(scene.map_, data, tmp_path / "camera.png")


@pytest.mark.parametrize(
    "distance, expected", [(30.0, (30.0,) * 4), ((5, 10, 15, 20), (5, 10, 15, 20))]
)
def test_camera_perception_range(distance, expected):
    camera = BEVCamera(5, Map(), perception_range=distance)
    data, _, _ = camera.update(frame=0, participants={}, participant_ids=[])
    assert data["metadata"]["perception_range"] == expected


def test_lidar_measures_the_nearest_surface_after_rotation():
    lidar = SingleLineLidar(4, Map(), perception_range=12, freq_scan=10, freq_detect=40)
    # Looking north, the first ray passes 0.3 m from the pedestrian's center.
    # A radius of 0.5 m places the near intersection 0.4 m before its projection.
    pedestrian = Pedestrian(1, width=1.0)
    pedestrian.add_state(State(0, x=1000.3, y=2005))
    vehicle = Vehicle(2, length=4, width=2)
    vehicle.add_state(State(0, x=1000, y=2009))
    actors = {1: pedestrian, 2: vehicle}
    data, _, _ = lidar.update(0, actors, [1, 2], position=Point(1000, 2000), heading=math.pi / 2)
    assert lidar.get_observation()[0] == pytest.approx(4.6)
    (cloud,) = data["participant_data"]["point_clouds"]
    np.testing.assert_allclose(cloud["points"], [[1000, 2004.6]], rtol=0, atol=1e-8)
    assert cloud["id"] == "lidar_4"


def test_lidar_ignores_pose_only_tracks():
    lidar = SingleLineLidar(0, Map())
    actor = Vehicle(1)
    actor.add_state(State(0, x=2))
    lidar.update(0, {1: actor}, [1], position=Point(0, 0))
    assert np.isinf(lidar.get_observation()).all()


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


@pytest.mark.smoke
@pytest.mark.render
def test_lidar_export_places_a_return_in_world_coordinates(tmp_path):
    map_ = Map()
    map_.set_boundary((990, 1010, 1990, 2010))
    lidar = SingleLineLidar(0, map_, perception_range=10.0, freq_detect=80.0)
    vehicle = Vehicle(1, length=4, width=2)
    vehicle.add_state(State(0, x=1005, y=2000, heading=0))
    data, _, _ = lidar.update(0, {1: vehicle}, [1], position=Point(1000, 2000), heading=0.0)

    # The eastward ray hits the rear edge three meters from the sensor.
    points = data["participant_data"]["point_clouds"][0]["points"]
    np.testing.assert_allclose(points, [[1003, 2000]])
    _render_sensor_output(map_, data, tmp_path / "lidar.png", expected_return=(1003, 2000))
    np.testing.assert_allclose(points, [[1003, 2000]])


@pytest.mark.integration
@pytest.mark.render
@pytest.mark.private_data
class TestSingleLineLidar:
    """SingleLineLidar-specific tests."""

    @pytest.mark.parametrize("mode", ["fixed", "bound"])
    def test_lidar_modes(self, tmp_path, mode, sensor_test_data):
        scene = sensor_test_data
        lidar = SingleLineLidar(6, scene.map_, perception_range=50.0)
        data = _update_sensor(lidar, scene, mode)
        assert lidar.is_bound == (mode == "bound")
        points = data["participant_data"]["point_clouds"][0]["points"]
        position = data["metadata"]["sensor_position"]

        assert points
        for x, y in points:
            assert math.hypot(x - position.x, y - position.y) <= lidar.max_perception_distance

        _render_sensor_output(scene.map_, data, tmp_path / "lidar.png")


@pytest.mark.parametrize("freq_scan, points", [(10.0, 8), (100.0, 1)])
def test_lidar_scan_frequency(freq_scan, points):
    lidar = SingleLineLidar(9, Map(), perception_range=50.0, freq_detect=85.0, freq_scan=freq_scan)
    lidar.update(0, {}, [])
    assert (lidar.freq_scan, lidar.freq_detect) == (freq_scan, 85.0)
    assert len(lidar.get_observation()) == points
