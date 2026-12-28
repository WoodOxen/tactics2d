<div class="page-path">Python API <span>/</span> tactics2d.physics</div>

# 运动模型 {#motion-models}

使用质点模型或单轨模型，根据控制输入更新[交通参与者的状态](participant.zh.md#tactics2d.participant.trajectory.State)。

[泊车环境中的车辆模型](../tutorial/train_parking_demo.ipynb)

默认的 `verify_states()` 按相邻两条观测之间的实际毫秒差检查动力学约束，适用于有缺帧或采样间隔不均匀的轨迹。

::: tactics2d.physics
    options: {toc_label: 动力学 API}
