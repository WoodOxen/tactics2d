# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for BEV camera element identifiers."""

from shapely.geometry import LineString, Polygon

from tactics2d.display.sensor.camera import BEVCamera
from tactics2d.map.element import Area, Junction, Lane, Map, RoadLine


def test_numeric_and_text_map_ids_remain_distinct():
    map_ = Map()
    for i, key in enumerate([1, "1", "int:1"]):
        map_.add_roadline(RoadLine(key, LineString([(0, i), (2, i)]), type_="line_thin"))
    camera = BEVCamera(0, map_)
    data, roads, _ = camera.update(0, {}, [])
    assert len(roads) == len(data["map_data"]["road_elements"]) == 3
    update, same_roads, _ = camera.update(1, {}, [], prev_road_id_set=roads)
    assert same_roads == roads
    assert update["map_data"]["road_elements"] == []


def test_bev_camera_accepts_string_map_element_ids():
    """Keep documented string IDs stable across incremental camera updates."""
    map_ = Map(name="string_ids")
    map_.add_area(
        Area(
            "int_area_110_0",
            Polygon([(0, 0), (4, 0), (4, 4), (0, 4)], holes=[[(1, 1), (2, 1), (2, 2), (1, 2)]]),
        )
    )
    map_.add_lane(
        Lane(
            "e0_l0", left_side=LineString([(5, 0), (5, 4)]), right_side=LineString([(7, 0), (7, 4)])
        )
    )
    map_.add_junction(
        Junction("int_junction_110_0", custom_tags={"shape": [(8, 0), (10, 0), (9, 2)]})
    )
    map_.add_junction(Junction("no_outline", custom_tags={}))
    map_.add_roadline(
        RoadLine(
            "e0_border_left", LineString([(11, 0), (11, 4)]), type_="line_thin", subtype="solid"
        )
    )

    camera = BEVCamera(id_=0, map_=map_)
    geometry_data, road_ids, _ = camera.update(frame=0, participants={}, participant_ids=None)

    expected_ids = {
        "map:area:int_area_110_0",
        "map:area-hole:int_area_110_0:0",
        "map:lane:e0_l0",
        "map:junction:int_junction_110_0",
        "map:roadline:e0_border_left",
    }
    assert road_ids == expected_ids
    assert {element["id"] for element in geometry_data["map_data"]["road_elements"]} == expected_ids

    next_data, next_road_ids, _ = camera.update(
        frame=1, participants={}, participant_ids=[], prev_road_id_set=road_ids
    )

    assert next_road_ids == expected_ids
    assert next_data["map_data"]["road_elements"] == []
    assert next_data["map_data"]["road_id_to_remove"] == []
