# Copyright (C) 2025, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""GIS parser implementation."""

import geopandas as gpd
import shapely
from shapely import GeometryType

from tactics2d.map.element import Map, RoadLine


class GISParser:
    """Read NGSIM line features in feet as two-dimensional roadlines in metres."""

    @staticmethod
    def _roadlines(geometries, start):
        """Expand line features in file order and convert their coordinates together."""
        parts = shapely.get_parts(geometries)
        lines = shapely.transform(parts, lambda xy: xy * 0.3048, include_z=False)
        for id_, line in enumerate(lines, start):
            yield RoadLine(str(id_), geometry=line, color="black", width=1.0)

    def parse(self, file_path: str | list[str]) -> Map:
        """Read line features, assigning IDs in file, feature, and part order.

        Args:
            file_path: Path to a `.shp` file or a list of such paths.

        Returns:
            map_ (Map): Roadlines from LineString and MultiLineString features.
        """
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
