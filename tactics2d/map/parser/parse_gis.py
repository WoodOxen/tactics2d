# Copyright (C) 2025, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""GIS parser implementation."""

import geopandas as gpd
import shapely
from pyproj import Proj
from shapely import GeometryType
from shapely.geometry import LineString, MultiLineString

from tactics2d.map.element import Map, RoadLine


class GISParser:
    """Read NGSIM line features in feet as two-dimensional roadlines in metres."""

    def __init__(self):
        self.projector = None

    @staticmethod
    def _roadlines(geometries, start):
        """Expand line features in file order and convert their coordinates together."""
        parts = shapely.get_parts(geometries)
        lines = shapely.transform(parts, lambda xy: xy * 0.3048, include_z=False)
        for id_, line in enumerate(lines, start):
            yield RoadLine(str(id_), geometry=line, color="black", width=1.0)

    def load_roadline(self, gdf_row, id_):
        """Convert a LineString row and return its roadline and the next available ID."""
        roadline = next(self._roadlines(LineString(gdf_row.geometry), id_))
        return roadline, id_ + 1

    def load_lane(self, gdf_row, id_):
        """Return a MultiLineString row's roadlines, no lane, and the next available ID."""
        roadlines = list(self._roadlines(MultiLineString(gdf_row.geometry), id_))
        return roadlines, None, id_ + len(roadlines)

    def load_area(self, gef_row):
        return

    def parse(self, file_path, projector: Proj = None):
        """Read line features, assigning IDs in file, feature, and part order.

        Args:
            file_path (str | list[str]): Path to a `.shp` file or a list of such paths.
            projector (Proj, optional): Retained for compatibility. Only the conversion
                from feet to metres is applied.

        Returns:
            map_ (Map): Roadlines from LineString and MultiLineString features.
        """
        self.projector = projector
        paths = [file_path] if isinstance(file_path, str) else file_path
        map_ = Map()

        with map_.batch_load():
            for path in paths:
                geometries = gpd.read_file(path, columns=[]).geometry.to_numpy()
                types = shapely.get_type_id(geometries)
                is_line = (types == GeometryType.LINESTRING) | (
                    types == GeometryType.MULTILINESTRING
                )
                for roadline in self._roadlines(geometries[is_line], len(map_.roadlines)):
                    map_.add_roadline(roadline)

        return map_
