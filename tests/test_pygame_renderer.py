# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for the pygame renderer compatibility layer."""


import os

import numpy as np
import pygame
import pytest
from shapely.geometry import LineString, Point, Polygon

from tactics2d.map.element import Area, Lane, Map, RoadLine
from tactics2d.participant.element import Cyclist, Pedestrian, Vehicle
from tactics2d.participant.trajectory import State


@pytest.fixture(autouse=True)
def use_dummy_video_driver(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    yield
    pygame.quit()


def _build_map() -> Map:
    map_ = Map("pygame-test")
    map_.add_area(
        Area(
            "1",
            Polygon(
                [(-8, -8), (8, -8), (8, 8), (-8, 8)], holes=[[(-1, -1), (1, -1), (1, 1), (-1, 1)]]
            ),
            color="dark-gray",
        )
    )
    map_.add_area(Area("2", Polygon([(3, -1), (4, -1), (4, 1), (3, 1)]), type_="obstacle"))
    map_.add_lane(
        Lane(
            "3",
            left_side=LineString([(-6, -3), (6, -3)]),
            right_side=LineString([(-6, -5), (6, -5)]),
        )
    )
    map_.add_roadline(
        RoadLine("4", LineString([(-6, 0), (6, 0)]), type_="line_thick", color="white")
    )
    map_.add_roadline(RoadLine("5", LineString([(-6, 3), (6, 3)]), type_="roadline"))
    return map_


def _vehicle(id_, x, y, heading=0.0):
    vehicle = Vehicle(id_, length=4.0, width=2.0, color="light-turquoise")
    vehicle.add_state(State(frame=0, x=x, y=y, heading=heading))
    return vehicle


def _pedestrian(id_, x, y):
    pedestrian = Pedestrian(id_, color="light-blue")
    pedestrian.add_state(State(frame=0, x=x, y=y, heading=0.0))
    return pedestrian


def _cyclist(id_, x, y):
    cyclist = Cyclist(id_, color="light-orange")
    cyclist.add_state(State(frame=0, x=x, y=y, heading=0.0))
    return cyclist


def test_pygame_render_manager_smoke():
    from tactics2d.display.renderers import RenderManager
    from tactics2d.display.sensor import BEVCamera

    map_ = _build_map()
    manager = RenderManager(fps=60, windows_size=(32, 32), off_screen=True)
    try:
        camera = BEVCamera(0, map_, perception_range=(10, 10, 10, 10))
        manager.add_sensor(camera, window_size=(16, 16), off_screen=True, main_sensor=True)
        manager.update({}, [], 0)
        manager.render()
        assert len(manager.get_observation()) == 1
        assert manager.graphic_driver == os.environ["SDL_VIDEODRIVER"]
    finally:
        manager.close()


def test_pygame_render_manager_binds_and_removes_missing_sensor():
    from tactics2d.display.renderers import RenderManager
    from tactics2d.display.sensor import BEVCamera

    map_ = _build_map()
    manager = RenderManager(fps=30, windows_size=(48, 48), layout_style="block", off_screen=True)
    try:
        camera = BEVCamera(1, map_, perception_range=(10, 10, 10, 10))
        hidden_camera = BEVCamera(2, map_, perception_range=(10, 10, 10, 10))
        vehicle = _vehicle(10, 0, 0, heading=0.2)

        manager.add_sensor(camera, window_size=(12, 12), off_screen=False, main_sensor=True)
        manager.add_sensor(hidden_camera, window_size=(12, 12), off_screen=True)
        manager.bind(1, 10)
        manager.update({10: vehicle}, [10], 0)

        assert manager.is_bound(1)
        assert manager.get_bind_id(1) == 10
        assert len(manager.get_observation()) == 2

        # Remove the vehicle from participants so the bound sensor is unbound.
        manager.update({}, [], 0)
        assert not manager.is_bound(1)
        assert len(manager.get_observation()) == 1

        manager.remove_sensor(2)
        assert manager.get_observation() == []
    finally:
        manager.close()


@pytest.mark.parametrize("reset", [False, True])
def test_removing_bound_sensor_releases_the_camera(reset):
    from tactics2d.display.renderers import RenderManager
    from tactics2d.display.sensor import BEVCamera

    manager = RenderManager(windows_size=(32, 32), off_screen=True)
    try:
        camera = BEVCamera(1, _build_map(), perception_range=(10, 10, 10, 10))
        manager.add_sensor(camera, window_size=(16, 16), off_screen=True)
        manager.bind(1, 0)
        assert camera.bind_id == 0
        if reset:
            manager.reset()
        else:
            manager.remove_sensor(1)
        assert not camera.is_bound
        assert not manager.is_bound(1)
        assert manager.get_observation() == []
    finally:
        manager.close()


def test_pygame_render_manager_rejects_unknown_layout():
    from tactics2d.display.renderers import RenderManager

    with pytest.raises(ValueError):
        RenderManager(layout_style="diagonal")


def test_top_down_camera_renders_map_and_participants():
    from tactics2d.display.renderers import PygameRenderer
    from tactics2d.display.sensor import BEVCamera

    map_ = _build_map()
    participants = {
        1: _vehicle(1, 0, 0),
        2: _pedestrian(2, 2, 2),
        3: _cyclist(3, -2, 2),
        4: _vehicle(4, 100, 100),
    }
    camera = BEVCamera(0, map_, perception_range=(10, 10, 10, 10))
    # scale = max(80/20, 80/20) = 4.0
    renderer = PygameRenderer((80, 80), 4.0, (10, 10, 10, 10), map_.boundary)

    # Static (full-map) render
    geometry_data, _, _ = camera.update(0, participants, [1, 2, 3, 4])
    renderer.render(geometry_data)
    first_observation = renderer.get_observation()
    assert first_observation.shape == (80, 80, 3)

    # Tracking render
    geometry_data, _, _ = camera.update(
        0, participants, [1, 2, 3, 4], position=Point(0, 0), heading=0.0
    )
    renderer.render(geometry_data, Point(0, 0), 0.0)
    bound_observation = renderer.get_observation()
    assert bound_observation.shape == (80, 80, 3)
    # At least two distinct colours should be present (background + elements).
    assert len(np.unique(bound_observation.reshape(-1, 3), axis=0)) > 1


def test_single_line_lidar_detects_obstacles_and_renders_points():
    from tactics2d.display.renderers import PygameRenderer
    from tactics2d.display.sensor import SingleLineLidar

    map_ = _build_map()
    lidar = SingleLineLidar(1, map_, perception_range=10.0, freq_scan=10.0, freq_detect=80.0)
    lidar.bind_with(1)
    # scale = max(80/20, 80/20) = 4.0
    renderer = PygameRenderer((80, 80), 4.0, (10, 10, 10, 10), map_.boundary)

    participants = {1: _vehicle(1, 0, 0), 2: _vehicle(2, 5, 0)}

    geometry_data, _, _ = lidar.update(0, participants, [1, 2], position=Point(0, 0), heading=0.0)
    renderer.render(geometry_data, Point(0, 0), 0.0, background_color=(0, 0, 0))

    observation = lidar.get_observation()
    assert observation.shape == (8,)
    assert np.isfinite(observation).any()
    assert renderer.surface.get_size() == (80, 80)


def test_single_line_lidar_reports_no_hits_without_obstacles():
    from tactics2d.display.sensor import SingleLineLidar

    map_ = Map("empty-lidar")
    map_.add_roadline(RoadLine("1", LineString([(-1, 0), (1, 0)])))
    lidar = SingleLineLidar(2, map_, perception_range=5.0, freq_scan=10.0, freq_detect=40.0)

    lidar.update(0, {}, [], position=Point(0, 0), heading=0.0)

    assert np.isinf(lidar.get_observation()).all()
