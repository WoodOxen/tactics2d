# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Regression checks for the offline CitySim repair and passenger route tools."""

import hashlib
import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
from defusedxml.common import DTDForbidden

from tools.citysim import check_sumo, repair_map

pytestmark = pytest.mark.dataset_parser


def _road(rid):
    return ET.fromstring(
        f"""
        <road id="{rid}" length="10"><lanes>
          <laneOffset s="0" a="-3" b="0" c="0" d="0"/>
          <laneSection>
            <left><lane id="1"><width sOffset="0" a="3" b="0" c="0" d="0"/></lane></left>
            <right><lane id="-1"><width sOffset="0" a="3" b="0" c="0" d="0"/></lane></right>
          </laneSection>
        </lanes></road>"""
    )


@pytest.mark.parametrize("problem", ["width", "offset", "predecessor"])
def test_split_checks_both_neighbours_before_editing(problem):
    prev, current, nxt = map(_road, [53, 78, 43])
    section = current.find("lanes/laneSection")
    section.remove(section.find("left"))
    section.find("right/lane/width").set("a", "6")
    if problem == "width":
        nxt.find(".//right/lane/width").set("a", "4")
    elif problem == "offset":
        nxt.find("lanes/laneOffset").set("a", "-4")
    else:
        lane = nxt.find(".//left/lane")
        ET.SubElement(ET.SubElement(lane, "link"), "predecessor", id="2")
    with pytest.raises(ValueError, match=f"43.*{problem}"):
        repair_map.split(current, prev, nxt)
    assert prev.find(".//link") is None
    assert section.find("left") is None


@pytest.mark.parametrize("problem", ["arc", "interior", "length", "empty"])
def test_slivers_refuse_invalid_geometry_without_mutating(problem):
    road = _road(807)
    plan = ET.SubElement(road, "planView")
    endpoint = ET.SubElement(plan, "geometry", s="0", length="0")
    ET.SubElement(endpoint, "arc" if problem == "arc" else "line")
    if problem != "empty":
        ET.SubElement(ET.SubElement(plan, "geometry", s="0", length="10"), "line")
    if problem == "interior":
        plan.insert(0, ET.fromstring('<geometry s="0" length="1"><line/></geometry>'))
    if problem == "length":
        road.set("length", "12")
    original = ET.tostring(road)
    with pytest.raises(ValueError, match="807"):
        repair_map.slivers(road)
    assert ET.tostring(road) == original


def test_map_recipe_preserves_curve_endpoints_and_tangents():
    road = ET.fromstring('<road length="10"><planView/></road>')
    start, end = np.array([0.0, 0.0]), np.array([10.0, 2.0])
    tangent = np.array([1.0, 0.0])
    repair_map.write_curve(road, repair_map.through([start, end], tangent, tangent))
    segments = road.findall("planView/geometry")
    assert len(segments) > 1
    point = start
    direction = tangent
    for g in segments:
        assert [float(g.get(k)) for k in ("x", "y")] == pytest.approx(point, abs=1e-8)
        h = float(g.get("hdg"))
        u = np.array([np.cos(h), np.sin(h)])
        assert u == pytest.approx(direction, abs=1e-8)
        coefficients = np.array([[float(g[0].get(k + axis)) for axis in "UV"] for k in "abcd"])
        world = coefficients @ np.array([u, [-u[1], u[0]]])
        point = point + world.sum(axis=0)
        deriv = np.arange(4) @ world
        direction = deriv / np.linalg.norm(deriv)
    assert point == pytest.approx(end, abs=1e-8)
    assert direction == pytest.approx(tangent, abs=1e-8)


def test_geometry_guard_survives_optimized_python():
    code = """
from xml.etree.ElementTree import fromstring
from tools.citysim.repair_map import slivers
road = fromstring('<road id="807" length="10"><planView>'
                  '<geometry s="0" length="0"><arc/></geometry>'
                  '<geometry s="0" length="10"><line/></geometry></planView><lanes/></road>')
try:
    slivers(road)
except ValueError as exc:
    if '807' not in str(exc):
        raise
else:
    raise RuntimeError('Invalid arc accepted under -O')
"""
    subprocess.run(
        [sys.executable, "-O", "-c", code],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
        timeout=60,
    )


def _pinned_map(tmp_path, monkeypatch, site, xml):
    source = tmp_path / f"{site}.xodr"
    source.write_text(xml)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    versions = {source.name: {"v4_sha256": digest, "v5_sha256": digest}}
    monkeypatch.setattr(repair_map, "__file__", str(tmp_path / "repair_map.py"))
    (tmp_path / "map_versions.json").write_text(json.dumps(versions))
    return source


def _assert_repair_rejected(source, *, match=None, error=ValueError):
    original = source.read_bytes()
    output = source.parent / "out"
    with pytest.raises(error, match=match):
        repair_map.repair(source, output)
    assert source.read_bytes() == original
    assert not output.exists()


def test_map_recipe_refuses_unknown_input(tmp_path):
    source = tmp_path / "Intersection_A.xodr"
    source.write_bytes(b"<OpenDRIVE/>")
    _assert_repair_rejected(source, match="verified V4")


def test_map_rejects_dtd_even_with_matching_digest(tmp_path, monkeypatch):
    source = _pinned_map(tmp_path, monkeypatch, "Test", "<!DOCTYPE OpenDRIVE><OpenDRIVE/>")
    _assert_repair_rejected(source, error=DTDForbidden)


def test_map_preserves_last_connection(tmp_path, monkeypatch):
    source = _pinned_map(
        tmp_path,
        monkeypatch,
        "Intersection_A",
        '<OpenDRIVE><road id="741" junction="4"/>'
        '<junction id="4"><connection connectingRoad="741"/></junction></OpenDRIVE>',
    )
    _assert_repair_rejected(source, match="741.*junction 4")


def test_map_reports_missing_element_before_serializing():
    road = ET.Element("road", id="78")
    with pytest.raises(ValueError, match="road 78"):
        repair_map._serialize_edits("<OpenDRIVE/>", {road: None})


def test_shared_junction_is_updated_once_and_preserves_projection():
    header = "<header><geoReference><![CDATA[+proj=utm +zone=17]]></geoReference></header>"
    ids = (741, 1499, 1769)
    roads = "".join(f'    <road id="{rid}" junction="4"></road>\n' for rid in ids)
    connections = "".join(f'<connection connectingRoad="{rid}"/>' for rid in (*ids, 100))
    original = (
        f"<OpenDRIVE>{header}\n{roads}"
        f'    <junction id="4">{connections}</junction>\n</OpenDRIVE>'
    )
    archive = ET.Element("excludedMovements")
    edits = repair_map._archive_turns(ET.fromstring(original), "Intersection_A", archive)
    result = repair_map._serialize_edits(original, edits)
    tree = ET.fromstring(result)
    assert header.encode() in result
    assert tree.findall("road") == []
    assert len(tree.findall("junction")) == 1
    assert [c.get("connectingRoad") for c in tree.findall("junction/connection")] == ["100"]
    assert [int(r.get("id")) for r in archive.findall("movement/road")] == list(ids)
    assert [int(c.get("connectingRoad")) for c in archive.findall("movement/connection")] == list(
        ids
    )


@pytest.mark.parametrize("content", ["<link/>", '<width sOffset="0" a="1" b="0" c="0" d="0"/>'])
def test_map_refuses_to_retire_active_lane(tmp_path, monkeypatch, content):
    roads = "".join(
        f'<road id="{rid}" length="1"><planView><geometry s="0" length="1">'
        "<line/></geometry></planView><lanes/></road>"
        for rid in (807, 809)
    )
    source = _pinned_map(
        tmp_path,
        monkeypatch,
        "Intersection_B",
        f'<OpenDRIVE>{roads}<road id="83"><lane id="-6">{content}</lane></road></OpenDRIVE>',
    )
    _assert_repair_rejected(source, match="83.*lane -6")


@pytest.mark.parametrize(
    "attributes, expected",
    [
        ({}, True),
        ({"allow": "all"}, True),
        ({"disallow": "all"}, False),
        ({"allow": "truck bus"}, False),
        ({"disallow": "passenger"}, False),
    ],
)
def test_sumo_passenger_access(attributes, expected):
    assert check_sumo.allowed(ET.Element("lane", attributes)) is expected


@pytest.mark.parametrize(
    "change, expected",
    [
        ({}, "PASS"),
        ({"arrival": "-1"}, "review"),
        ({"vaporized": "true"}, "review"),
        ({"departLane": "a_1"}, "review"),
        ({"arrivalLane": "b_0"}, "review"),
    ],
)
def test_sumo_trip_must_finish_on_requested_lanes(change, expected):
    trip = dict(arrival="8", departLane="a_0", arrivalLane="b_1") | change
    row = check_sumo._result_row("site", ("a", "0", "b", "1", "s"), trip)
    assert row[-1] == expected


@pytest.fixture
def sumo_bin(tmp_path, monkeypatch):
    folder = tmp_path / "SUMO installation" / "bin"
    folder.mkdir(parents=True)
    for name in ("netconvert", "sumo"):
        exe = folder / (name + ".exe" if os.name == "nt" else name)
        exe.touch(mode=0o755)
    monkeypatch.delenv("SUMO_HOME", raising=False)
    monkeypatch.setenv("PATH", str(folder))
    return folder


def test_sumo_lookup_order_and_missing_tool(tmp_path, sumo_bin, monkeypatch):
    assert check_sumo._executable("sumo", None).parent == sumo_bin
    monkeypatch.setenv("SUMO_HOME", str(tmp_path / "missing"))
    with pytest.raises(FileNotFoundError, match="--sumo-bin"):
        check_sumo._executable("sumo", None)
    assert check_sumo._executable("sumo", sumo_bin).parent == sumo_bin
    monkeypatch.setenv("SUMO_HOME", str(sumo_bin.parent))
    monkeypatch.setenv("PATH", "")
    assert check_sumo._executable("netconvert", None).parent == sumo_bin
    with pytest.raises(FileNotFoundError, match="netconvert"):
        check_sumo.check(tmp_path / "a.xodr", tmp_path / "out", sumo_bin=tmp_path / "missing")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan")])
def test_sumo_requires_finite_timeout(tmp_path, timeout):
    with pytest.raises(ValueError, match="timeout"):
        check_sumo.check(tmp_path / "a.xodr", tmp_path / "out", timeout=timeout)


@pytest.mark.parametrize("failure", ["timeout", "exit", "network", "trips"])
def test_sumo_reports_errors_and_refuses_dtd(tmp_path, sumo_bin, monkeypatch, failure):
    def run(args, **kwargs):
        assert Path(args[0]).parent == sumo_bin
        assert kwargs["timeout"] == 12 and kwargs["check"]
        assert not kwargs.get("shell")
        if failure == "timeout":
            raise subprocess.TimeoutExpired(args, 12)
        if failure == "exit":
            raise subprocess.CalledProcessError(2, args)
        if "-o" in args:
            net = Path(args[args.index("-o") + 1])
            if failure == "network":
                net.write_text("<!DOCTYPE net><net/>")
            else:
                net.write_text(
                    '<net><edge id="a"><lane index="0"/></edge>'
                    '<edge id="b"><lane index="0"/></edge>'
                    '<connection from="a" to="b" fromLane="0" toLane="0"/></net>'
                )
        else:
            Path(args[args.index("--tripinfo-output") + 1]).write_text("<!DOCTYPE trips><trips/>")

    monkeypatch.setattr(subprocess, "run", run)
    error = {"timeout": TimeoutError, "exit": RuntimeError}.get(failure, DTDForbidden)
    with pytest.raises(error, match="convert.log" if failure in ("timeout", "exit") else None):
        check_sumo.check(tmp_path / "site A.xodr", tmp_path / "output", timeout=12)
    assert not (tmp_path / "output/routes.csv").exists()
