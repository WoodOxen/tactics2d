<div class="page-path">Python API <span>/</span> tactics2d.physics</div>

# 运动模型 {#motion-models}

使用质点模型或单轨模型，根据控制输入更新[交通参与者的状态](participant.zh.md#tactics2d.participant.trajectory.State)。

[泊车环境中的车辆模型](../tutorial/train_parking_demo.ipynb)

默认的 `verify_states()` 按相邻两条观测之间的实际毫秒差检查动力学约束，适用于有缺帧或采样间隔不均匀的轨迹。

`PhysicsModelBase` 定义单步运动接口和轨迹检查流程，`PointMass` 直接继承它。
运动学、动力学和漂移三个单轨模型通过 `SingleTrackModelBase` 共用转向、速度、加速度限制，积分时间设置和可达性检查。
运动学模型在指定轮胎附着系数时还会限制航向变化。

## 单步输入和结果

首个参数为 `state`，最后一个可选参数 `interval` 的单位为毫秒。加速度用米每二次方秒，
转向角用弧度，车轮角速度用弧度每秒。单轨模型返回具名元组，控制量为限幅后实际施加的值。

| 模型 | 按顺序传入的物理量 | 返回值 |
|---|---|---|
| `PointMass` | `accel=(ax, ay)` | `State` |
| `SingleTrackKinematics`、`SingleTrackDynamics` | `accel, delta` | `SingleTrackStep(next_state, accel, delta)` |
| `SingleTrackDrift` | `omega_wf, omega_wr, accel, delta` | `DriftStep(next_state, next_omega_wf, next_omega_wr, accel, delta)` |

例如，运动学模型可用 `result.next_state` 读取下一状态，也可继续用
`next_state, accel, delta = result` 解包。漂移模型将 `result.next_omega_wf` 和
`result.next_omega_wr` 分别作为下一步的前、后轮角速度输入。

::: tactics2d.physics
    options: {toc_label: 动力学 API}
