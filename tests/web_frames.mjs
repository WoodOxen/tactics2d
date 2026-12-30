// Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
// SPDX-License-Identifier: GPL-3.0-or-later

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import vm from "node:vm";

// Use the browser's scene graph and replace just the GPU, DOM, socket and clock.
const paints = [];
const acknowledgements = [];
const element = () => ({
  clientWidth: 160, clientHeight: 90,
  style: {}, classList: { toggle() {} }, appendChild() {}, remove() {}, addEventListener() {}
});
const context = vm.createContext({
  window: {
    location: {}, addEventListener() {},
    requestAnimationFrame: (draw) => paints.push(draw)
  },
  document: { createElement: element, getElementById: element, querySelectorAll: () => [] },
  ResizeObserver: class { observe() {} disconnect() {} },
  WebSocket: class {
    static OPEN = 1;
    readyState = 1;
    addEventListener() {}
    send(data) { acknowledgements.push(JSON.parse(data)); }
  },
  TestRenderer: class {
    domElement = element();
    draws = 0;
    render() { this.draws++; }
    setSize() {}
    setPixelRatio() {}
    dispose() { this.disposed = true; }
  },
  performance
});
const frontend = new URL("../tactics2d/display/renderers/web/static/", import.meta.url);
const read = (file) => readFileSync(new URL(file, frontend), "utf8");
const app = new vm.SourceTextModule(read("app.js") + "\nexport { RenderManager };", { context });
const headless = new vm.SourceTextModule(
  'export * from "three"; export const WebGLRenderer = TestRenderer;', { context }
);
const three = new vm.SourceTextModule(read("vendor/three.module.js"), { context });
await app.link((name, from) => from === app ? headless : three);
await app.evaluate();
const manager = new app.namespace.RenderManager();

function send(seq, sensors, options = {}) {
  const message = {
    type: "frame.update", frame_id: seq * 40, seq,
    payload: { layout: "grid", sensors, remove_missing_sensors: false, ...options }
  };
  manager.handleMessage({ data: JSON.stringify(message) });
}

function paint(seq) {
  assert.equal(paints.length, 1);
  assert.deepEqual(acknowledgements, []);
  paints.pop()();
  assert.deepEqual(acknowledgements.splice(0), [
    { type: "render.ack", frame_id: seq * 40, seq }
  ]);
}

const road = (id) => ({ id, shape: "line", geometry: [[0, 0], [1, 0]] });
const person = (id, x) => ({ id, shape: "circle", position: [x, 0] });
send(0, [{
  id: "a", map_data: { road_elements: [road("A")] },
  participant_data: { participants: [person(0, 0)] }
}]);
paint(0);
const view = manager.sensors.get("a");
const draws = view.renderer.draws;
const released = [];
view.roadObjects.get("A").geometry.addEventListener("dispose", () => released.push("road"));
view.participantObjects.get(0).material.addEventListener("dispose", () => released.push("person"));

// The only A -> B transition precedes an empty road delta in the same repaint.
send(1, [{
  id: "a", position: [100, 0], yaw: 1, viewport_aspect: 1,
  map_data: { road_id_to_remove: ["A"], road_elements: [road("B")] },
  participant_data: { participant_id_to_remove: [0], participants: [person(1, 1)] }
}]);
send(2, [{ id: "a", map_data: {}, participant_data: { participants: [person(1, 2)] } }]);
paint(2);
assert.deepEqual([...view.roadObjects.keys()], ["B"]);
assert.deepEqual([...view.participantObjects.keys()], [1]);
assert.deepEqual(released.sort(), ["person", "road"]);
assert.equal(view.camera.position.x, 100);
assert.equal(view.camera.rotation.z, 1);
assert.equal(view.viewport.style.width, "90px");
assert.equal(view.participantObjects.get(1).position.x, 2);
assert.equal(view.renderer.draws, draws + 1);

// The two publishers interleave. Removing one sensor must survive the next frame.
send(3, [{ id: "b" }]);
send(4, [{ id: "a" }]);
send(5, [{ id: "b", map_data: { road_elements: [road("C")] } }]);
paint(5);
const other = manager.sensors.get("b");
assert.deepEqual([...other.roadObjects.keys()], ["C"]);
assert.equal(view.renderer.draws, draws + 2);
send(6, [], { sensor_id_to_remove: ["b"] });
send(7, [{ id: "a" }]);
paint(7);
assert.equal(other.renderer.disposed, true);
assert.deepEqual([...manager.sensors.keys()], ["a"]);

// A recovery snapshot replaces stale state even if the last publisher was shared.
send(8, [{ id: "c" }]);
send(9, [{ id: "a", map_data: { road_elements: [road("D")] } }], { replace_state: true });
send(10, [{ id: "a" }]);
paint(10);
assert.deepEqual([...manager.sensors.keys()], ["a"]);
assert.equal(manager.sensors.get("a"), view);
assert.deepEqual([...view.roadObjects.keys()], ["D"]);
assert.equal(view.camera.position.x, 0);
assert.equal(view.camera.rotation.z, 0);
assert.equal(view.viewport.style.width, "160px");
assert.equal(view.participantObjects.size, 0);
assert.equal(view.scene.children.length, 1);

// A background tab may receive many messages while painting is suspended.
const previous = view.renderer.draws;
for (let seq = 11; seq <= 1010; seq++) {
  send(seq, [{ id: "a", participant_data: { participants: [person(0, seq)] } }]);
}
paint(1010);
assert.equal(view.renderer.draws, previous + 1);
assert.equal(view.participantObjects.get(0).position.x, 1010);
assert.equal(view.scene.children.length, 2);
