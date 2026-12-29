# Copyright (C) 2023, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Parser module."""


from typing import TYPE_CHECKING

from tactics2d.utils.lazy_imports import lazy_exports

if TYPE_CHECKING:
    from .parse_gis import GISParser
    from .parse_net_xml import NetXMLParser
    from .parse_nuscenes import NuScenesMapParser
    from .parse_osm import OSMParser
    from .parse_xodr import XODRParser

__getattr__, __dir__ = lazy_exports(
    globals(),
    {
        "GISParser": ".parse_gis",
        "NetXMLParser": ".parse_net_xml",
        "NuScenesMapParser": ".parse_nuscenes",
        "OSMParser": ".parse_osm",
        "XODRParser": ".parse_xodr",
    },
)

__all__ = ["GISParser", "OSMParser", "XODRParser", "NetXMLParser", "NuScenesMapParser"]
