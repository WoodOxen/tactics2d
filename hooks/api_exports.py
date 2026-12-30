# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Expand *_LAZY in package __all__ for static API documentation."""

from ast import literal_eval

from griffe import Extension


class LazyExports(Extension):
    """Read the export table without importing optional dependencies."""

    def on_module_members(self, *, mod, **kwargs):
        if "_LAZY" not in map(str, mod.exports or ()):
            return

        # Griffe sees the TYPE_CHECKING imports but cannot unpack a dictionary.
        lazy = literal_eval(str(mod.members["_LAZY"].value))
        for name, source in lazy.items():
            if mod.imports.get(name) != f"{mod.path}{source}.{name}":
                raise ValueError(f"Check the TYPE_CHECKING import for {mod.path}.{name}")
        mod.exports = [name for name in mod.exports if str(name) != "_LAZY"] + list(lazy)
