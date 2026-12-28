# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Resolve package exports on first access."""

from importlib import import_module


def lazy_exports(namespace, sources: dict[str, str], *, submodules=()):
    """Return module hooks for lazy attribute access and discovery.

    Pass the module's globals, a mapping from exported names to source modules,
    and any child modules reachable as attributes. Resolving a name caches the
    object in that namespace. Listing names with `dir()` does not import them.
    """
    package = namespace["__name__"]

    def resolve(name: str):
        if name in submodules:
            return import_module(f".{name}", package)
        if name not in sources:
            raise AttributeError(f"module {package!r} has no attribute {name!r}")
        value = getattr(import_module(sources[name], package), name)
        namespace[name] = value
        return value

    def names():
        return sorted(set(namespace).union(sources, submodules))

    return resolve, names
