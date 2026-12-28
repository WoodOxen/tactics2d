<div class="page-path">Python API <span>/</span> tactics2d.physics</div>

# Motion models

Advance a [participant's state](participant.md#tactics2d.participant.trajectory.State) with a point-mass or single-track model.

[Vehicle dynamics in the parking environment](../tutorial/train_parking_demo.ipynb)

The default `verify_states()` checks each consecutive pair of observations using their
actual timestamp difference in milliseconds. This covers missing frames and uneven grid spacing.

::: tactics2d.physics
    options: {toc_label: Physics API}
