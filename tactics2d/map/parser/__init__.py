# Copyright (C) 2023, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Parser module."""

from typing import TYPE_CHECKING

from tactics2d.utils.lazy_imports import lazy_exports

from .parse_net_xml import NetXMLParser

if TYPE_CHECKING:
    from .parse_gis import GISParser
    from .parse_nuscenes import NuScenesMapParser
    from .parse_osm import OSMParser
    from .parse_xodr import XODRParser

_LAZY = {
    "GISParser": ".parse_gis",
    "NuScenesMapParser": ".parse_nuscenes",
    "OSMParser": ".parse_osm",
    "XODRParser": ".parse_xodr",
}

__getattr__, __dir__ = lazy_exports(globals(), _LAZY)
__all__ = ["NetXMLParser", *_LAZY]
