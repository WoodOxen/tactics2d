<div class="page-path">Python API <span>/</span> tactics2d.traffic</div>

# Traffic scenarios {#traffic-scenarios}

Detect events such as collisions and lane departures. In [simulation environments](envs.md), check the scenario and traffic statuses to see why an episode ended.

[Check the outcome of a parking episode](../tutorial/train_parking_demo.ipynb)

## Replay a recording

<!-- --8<-- [start:replay] -->
```python
from tactics2d.traffic import ScenarioReplay, ScenarioStatus

replay = ScenarioReplay(scene)
states = replay.get_observation()
while replay.scenario_status != ScenarioStatus.COMPLETED:
    states = replay.update()
```
<!-- --8<-- [end:replay] -->

The observation maps active IDs to independent states at `replay.frame` (absolute ms).
A missing frame removes a moving actor from that observation. Static obstacles remain
visible throughout their declared lifetime, even after a reset. Supply a next-frame `State` to `update`
to replace the annotated ego for one step. Use `reset(start_time_ms=...)` to start at a
grid point with fresh histories. Treat the shared sample map as read-only.
Traffic status remains `UNKNOWN` unless events are evaluated separately.

::: tactics2d.traffic
    options: {toc_label: Traffic API}

::: tactics2d.traffic.event_detection
    options: {toc_label: Event detection API}
