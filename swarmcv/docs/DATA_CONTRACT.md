# 数据契约与评价口径

## 数据层

```text
raw/      AirSim 原始 RPC 数据、压缩图像、IMU、原始命令
aligned/  统一时间轴的多机状态与传感器记录
derived/  局部 BEV、训练窗口、风险标签、邻机通信特征
```

任何 `derived/` 样本必须能够从 `raw/` 加 manifest 重建。

## 当前 telemetry.jsonl 合约

每一行是一个跨无人机同步快照：

```json
{
  "t_wall_s": 1.25,
  "vehicles": {
    "Drone1": {
      "sim_timestamp_ns": 0,
      "position_ned_m": [0.0, 0.0, -4.0],
      "velocity_ned_mps": [0.0, 0.0, 0.0],
      "linear_acceleration_ned_mps2": [0.0, 0.0, 0.0],
      "orientation_xyzw": [0.0, 0.0, 0.0, 1.0],
      "angular_velocity_radps": [0.0, 0.0, 0.0],
      "collision": false,
      "imu": {"linear_acceleration": [], "angular_velocity": []},
      "image_path": "frames/Drone1/000000.png"
    }
  }
}
```

`image_path` 仅在启用 `--capture-images` 时存在。

## 指标

### 机间安全

\[
d_{min}=\min_{t,i<j}\|p_i(t)-p_j(t)\|_2
\]

当前评价器使用：

```text
d_min > inter_uav_safe_distance_m
```

作为硬门禁。阈值在当前 config 中仅为 pilot 值，最终阈值必须根据机体包络、定位误差、控制误差和风险预算冻结。

### 障碍安全

若场景 manifest 提供 axis-aligned box 障碍，evaluator 计算机体包络到 AABB 的 signed clearance。没有障碍物 manifest 时，不会虚构几何距离，但 AirSim collision 仍然是硬失败。

### 队形误差

固定 Square 阶段：

\[
e_F(t)=\sqrt{\frac{1}{N}\sum_i \|p_i(t)-f_i^*\|_2^2}
\]

报告 mean、P95 和 max。引入旋转/缩放/remap 后，必须改成对齐后的形状残差并将槽位映射写入 log。

### 动力学

速度来自遥测；加速度由相邻速度有限差分；jerk 由相邻加速度有限差分。任何速度、加速度或 jerk 超过 config 阈值都会使 `dynamics_ok=false`。
