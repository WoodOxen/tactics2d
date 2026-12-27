# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Rebuild the audited OpenDRIVE working set from the locked CitySim 4.0 maps."""
import argparse
import hashlib
import json
import re
import xml.etree.ElementTree as ET  # nosec B405
from copy import deepcopy
from pathlib import Path

import numpy as np

# All XML reads use SafeET. The standard library only builds and writes elements.
from defusedxml import ElementTree as SafeET
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar


def unit(h):
    return np.array([np.cos(h), np.sin(h)])


def normal(v):
    return np.array([-v[1], v[0]])


def pose(road, s):
    g = max(
        (v for v in road.find("planView") if float(v.get("s")) <= s + 1e-10),
        key=lambda v: float(v.get("s")),
    )
    p = np.array([float(g.get("x")), float(g.get("y"))])
    h = float(g.get("hdg"))
    v = unit(h)
    ds = s - float(g.get("s"))
    if g[0].tag == "line":
        return p + ds * v, v
    if g[0].tag == "arc":
        k = float(g[0].get("curvature"))
        end = unit(h + k * ds)
        return p + (normal(v) - normal(end)) / k, end
    raise ValueError(f"Unexpected geometry {g[0].tag} on road {road.get('id')}")


def through(points, start, end):
    pts = np.array(points)
    x = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    fit = CubicSpline(x, pts, bc_type=((1, start), (1, end)))
    # Reparameterize by arc length and refit with shared derivatives at all joins.
    u = np.linspace(0, x[-1], 1501)
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(fit(u), axis=0), axis=1))]
    knots = np.linspace(0, arc[-1], max(16, int(arc[-1] / 1.15)) + 1)
    return CubicSpline(knots, fit(np.interp(knots, arc, u)), bc_type=((1, start), (1, end)))


def write_curve(road, fit):
    length = float(road.get("length"))
    dx = np.diff(fit.x)
    poly = fit.c[::-1].transpose(1, 0, 2) * dx[:, None, None] ** np.arange(4)[None, :, None]
    u, w = np.polynomial.legendre.leggauss(12)
    t = (u[None, :, None] + 1) / 2
    speeds = np.linalg.norm(
        poly[:, 1, None] + t * (2 * poly[:, 2, None] + 3 * t * poly[:, 3, None]), axis=2
    )
    if not speeds.min() > 1e-5:
        raise ValueError("Degenerate reference curve on road 118")
    lengths = speeds @ w / 2
    s = np.r_[0, np.cumsum(lengths)]
    ratio = s[-1] / length
    for obj in road.findall("objects/object") + road.findall("signals/signal"):
        old_s = float(obj.get("s"))
        anchor, h = pose(road, old_s)
        anchor += float(obj.get("t")) * normal(h)
        angle = np.arctan2(h[1], h[0])
        station = minimize_scalar(
            lambda k: np.sum((fit(k) - anchor) ** 2), bounds=(0, fit.x[-1]), method="bounded"
        ).x
        v = fit(station, 1)
        v /= np.linalg.norm(v)
        delta = anchor - fit(station)
        if abs(delta @ v) > 0.03:
            continue
        obj.set("s", str(np.interp(station, fit.x, s) / ratio))
        obj.set("t", str(delta @ normal(v)))
        if "hdg" in obj.attrib:
            obj.set("hdg", str(float(obj.get("hdg")) + angle - np.arctan2(v[1], v[0])))
    road.set("length", str(s[-1]))
    for e in road.iter():
        if e.tag == "geometry":
            continue
        for k in ("s", "sOffset", "sStart", "sEnd"):
            if k in e.attrib:
                e.set(k, str(min(s[-1], float(e.get(k)) * ratio)))
        if e.tag in ("width", "border", "elevation", "superelevation", "laneOffset", "shape"):
            for power, k in enumerate("bcd", 1):
                e.set(k, str(float(e.get(k)) / ratio**power))
    plan = road.find("planView")
    plan.clear()
    for a, c, ds in zip(s, poly, lengths):
        v = c[1] / np.linalg.norm(c[1])
        b = c @ np.array([v, normal(v)]).T
        b[0] = 0
        b[1, 1] = 0
        g = ET.SubElement(
            plan,
            "geometry",
            s=str(a),
            length=str(ds),
            x=str(c[0, 0]),
            y=str(c[0, 1]),
            hdg=str(np.arctan2(v[1], v[0])),
        )
        ET.SubElement(
            g,
            "paramPoly3",
            pRange="normalized",
            **{k + axis: str(b[j, i]) for i, axis in enumerate("UV") for j, k in enumerate("abcd")},
        )


def evaluate(elem, tag, s):
    key = "sOffset" if tag == "width" else "s"
    record = max(
        (v for v in elem.findall(tag) if float(v.get(key)) <= s), key=lambda v: float(v.get(key))
    )
    ds = s - float(record.get(key))
    a, b, c, d = (float(record.get(k)) for k in "abcd")
    return a + ds * (b + ds * (c + ds * d))


def xml(road):
    ET.indent(road, space="    ", level=1)
    return "    " + ET.tostring(road, encoding="unicode").rstrip()


def road(tree, rid):
    node = tree.find(f"road[@id='{rid}']")
    if node is None:
        raise ValueError(f"Missing road {rid}")
    return node


def constant(e, value):
    e.attrib.update(a=str(value), b="0", c="0", d="0")


def split(r, prev, nxt):
    """Restore opposite travel lanes using the adjacent signed offsets in metres."""
    # The two flanking roads have matching outside edges, widths and opposite lanes.
    lanes = r.find("lanes")
    section = lanes.find("laneSection")
    right = section.find("right/lane")
    total = float(right.find("width").get("a"))
    length = float(r.get("length"))
    widths = []
    links = []
    for other, side, s in [(prev, "successor", float(prev.get("length"))), (nxt, "predecessor", 0)]:
        lane = other.find("lanes/laneSection/left/lane[@id='1']")
        w = evaluate(lane, "width", s)
        combined = w + evaluate(other.find("lanes/laneSection/right/lane"), "width", s)
        offset = evaluate(other.find("lanes"), "laneOffset", s)
        context = f"Road {other.get('id')} at s={s} m"
        if not abs(combined - total) < 1e-5:
            raise ValueError(f"{context} has width {combined} m, expected {total} m")
        if not abs(offset + w) < 1e-6:
            raise ValueError(f"{context} has offset {offset} m, expected {-w} m")
        if lane.find(f"link/{side}") is not None:
            raise ValueError(f"{context} already has a {side} for lane 1")
        widths.append(w)
        links.append((lane, side))
    # Only update links once both neighbours agree with the proposed split.
    for lane, side in links:
        link = lane.find("link")
        if link is None:
            link = ET.Element("link")
            lane.insert(0, link)
        ET.SubElement(link, side, id="1")
    left = deepcopy(right)
    left.set("id", "1")
    for q in left.findall("link/*"):
        q.set("id", "1")
    for t in left.findall("userData"):
        left.remove(t)
    group = ET.Element("left")
    group.append(left)
    section.insert(0, group)
    a, b = widths
    for node, z, sign in [
        (lanes.find("laneOffset"), -a, -1),
        (left.find("width"), a, 1),
        (right.find("width"), total - a, -1),
    ]:
        constant(node, z)
        node.set("c", str(sign * 3 * (b - a) / length**2))
        node.set("d", str(-sign * 2 * (b - a) / length**3))


def slivers(r):
    """Remove endpoint segments below numerical resolution, preserving the road length."""
    plan = r.find("planView")
    rid = r.get("id")
    retained = []
    for g in plan:
        size = float(g.get("length"))
        if size > 1e-10:
            retained.append(g)
        elif not (size >= 0 and len(g) == 1 and g[0].tag == "line" and g in (plan[0], plan[-1])):
            raise ValueError(f"Road {rid} has an invalid sliver at s={g.get('s')} m")
    if not retained:
        raise ValueError(f"Road {rid} would have no geometry after removing slivers")
    last = retained[-1]
    start = float(last.get("s")) if len(retained) > 1 else 0
    length = start + float(last.get("length"))
    original = float(r.get("length"))
    if not abs(length - original) < 1e-9:
        raise ValueError(f"Road {rid} length would change from {original} m to {length} m")
    plan[:] = retained
    plan[0].set("s", "0")
    r.set("length", str(length))
    for parent in [r.find("lanes"), *r.findall("lanes/laneSection/*/lane")]:
        for tag, key in [("laneOffset", "s"), ("width", "sOffset")]:
            nodes = parent.findall(tag)
            if not nodes:
                continue
            if len(nodes) > 1 and float(nodes[1].get(key)) < 1e-10:
                parent.remove(nodes[0])
                nodes = nodes[1:]
                nodes[0].set(key, "0")
            if len(nodes) > 1 and abs(float(nodes[-1].get(key)) - length) < 1e-9:
                parent.remove(nodes[-1])


def _archive_turns(tree, site, archived):
    """Return road removals and junction updates for the audited self-intersections."""
    changed = []
    loops = {
        "Intersection_A": [741, 1499, 1769],
        "Intersection_D": [173, 580, 687, 699, 712, 724, 898],
        "Intersection_E": [173, 580, 687, 699, 712, 724, 898],
    }.get(site, [])
    for rid in loops:
        r = road(tree, rid)
        j = tree.find(f"junction[@id='{r.get('junction')}']")
        if j is None or len(j.findall("connection")) <= 1:
            raise ValueError(
                f"Removing road {rid} would leave junction {r.get('junction')} disconnected"
            )
        connections = j.findall(f"connection[@connectingRoad='{rid}']")
        if len(connections) != 1:
            raise ValueError(f"Expected one connection for road {rid}, found {len(connections)}")
        conn = connections[0]
        archive = ET.SubElement(archived, "movement", site=site, reason="self_intersection")
        archive.extend([r, conn])
        j.remove(conn)
        changed.append((r, None))
        changed.append((j, j))
    return changed


def _repair_roads(tree, site):
    """Apply the site-specific geometry corrections and return the affected roads."""
    if site == "Intersection_A":
        split(road(tree, 78), road(tree, 53), road(tree, 43))
        r = road(tree, 1435)
        constant(r.find("lanes/laneOffset"), -3.5)
        constant(r.find("lanes/laneSection/left/lane/width"), 3.5)
        return [road(tree, i) for i in (53, 43, 78, 1435)]
    if site == "Intersection_B":
        for i in (807, 809):
            slivers(road(tree, i))
        z = road(tree, 83).find(".//lane[@id='-6']")
        if (
            z is None
            or z.find("link") is not None
            or not all(abs(evaluate(z, "width", s)) < 1e-9 for s in range(62))
        ):
            raise ValueError("Road 83 requires an unlinked zero-width lane -6")
        z.set("type", "none")
        constant(z.find("width"), 0)
        r = road(tree, 118)
        p, h = pose(r, 0)
        q, k = pose(r, float(r.get("length")))
        write_curve(r, through([p, q], h, k))
        return [road(tree, i) for i in (807, 809, 83, 118)]
    return []


def _serialize_edits(text, changed):
    """Replace edited elements once, preserving untouched XML and projection CDATA."""
    edits = {}
    for old, new in changed:
        key = (old.tag, old.get("id"))
        if key in edits:
            continue
        pattern = rf'(?m)^    <{old.tag} [^>]*?\bid="{old.get("id")}"'
        match = re.search(pattern, text)
        if match is None:
            raise ValueError(f"Missing {key} in {source}")
        start = match.start()
        end = text.index("</" + old.tag + ">", start) + len(old.tag) + 3
        edits[key] = (start, end, xml(new) if new is not None else "")
    for start, end, value in sorted(edits.values(), reverse=True):
        text = text[:start] + value + text[end:]
    return text.encode("utf-8")


def repair(source: Path, output: Path):
    """Upgrade one checksum-pinned V4 map in a new directory, archiving removed movements."""
    versions = json.loads(Path(__file__).with_name("map_versions.json").read_text(encoding="utf-8"))
    version = versions.get(source.name)
    raw = source.read_bytes()
    if not version or hashlib.sha256(raw).hexdigest() != version["v4_sha256"]:
        raise ValueError(f"Expected a verified V4 map: {source}")
    text = raw.decode("utf-8")
    site = source.stem
    archived = ET.Element("excludedMovements")
    tree = SafeET.fromstring(text, forbid_dtd=True)
    changed = _archive_turns(tree, site, archived)
    changed.extend((node, node) for node in _repair_roads(tree, site))
    result = _serialize_edits(text, changed)
    if hashlib.sha256(result).hexdigest() != version["v5_sha256"]:
        raise ValueError(f"Unexpected V5 output for {source}. Check numerical library versions.")
    output.mkdir(parents=True, exist_ok=False)
    (output / source.name).write_bytes(result)
    ET.ElementTree(archived).write(output / "excluded.xml", encoding="utf-8")
    config = dict(
        fps=30,
        target_fps=10,
        xodr_file=source.name,
        course_axis_deg=version["course_axis_deg"],
        offset_m=version["offset_m"],
        skip_missing_gps=True,
    )
    (output / "citysim.json").write_text(json.dumps(config, indent=2), encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    repair(args.source, args.output)
