# 发布样本 v1

一次联合任务只占 `runs/YYYY-MM-DD/UI_<id>/` 下一个目录：`episode.json` 和
`video/{Drone1,...,DroneN,overview}.mp4`。不重编码，不保存逐帧图片。`overview` 仅供复核。

## 保存约定

- 人工 Pass 是发布入口，自动 QA 不等于 Pass。Staging 仍分文件记录，供中断恢复和复核。
- 原始证据和人工身份在 `system/console/approval-evidence/YYYY-MM-DD/<id>/`，不进发布包；内部视频与发布视频是同一文件的硬链接。服务按不可变归档对待两者，不支持就地编辑。跨文件系统或不支持硬链接时拒绝保存，不静默复制视频。
- 正式目录以原子重命名提交；提交前失败时样本仍可复核。历史 `runs/` 不回写；从工作台导出旧样本时只在临时空间生成同一发布格式。缺少必要证据时给出错误，不编造字段。
- `episode.json` 保留采集时实际使用的指令（新协议英文，历史不翻译）。`task` 是指令与任务条件，`agents` 描述身份和初态，`frames`、`states`、`actions` 各用自己的采样时刻；`result` 是监督/评测数据，不应作为策略输入。
- 仿真时钟原点 `clock.origin_ns` 是十进制字符串，避免 JavaScript 丢失整型精度。所有 `t_ns` 为相对此原点的整数纳秒。世界位置和速度用 NED（米、米/秒），四元数顺序 xyzw。每路 `frames.streams[name].t_ns[i]` 对应 MP4 的第 i 帧（从零开始）。有采样调度日志时，`frames.samples[i]` 给出同一帧的调度和状态时间；旧协议没有则为 null。
- `states` 按机记录完整原始状态，不按视频帧率重采样。`actions` 按原始控制时刻记录，控制器未再下发指令的终态不补动作。相机实测姿态与机身姿态区分；没测到的字段不推断。地标接近任务使用记录下来的全编队终点证据。
- `states.columns` 定义每机状态数组的列；`actions[].velocity_ned_mps` 用机号索引。新采集若有图像位姿回读，会写入 `frames.samples[i].fpv_poses`；不以机身朝向补相机朝向。规划槽位、地标位置与指定接近朝向放在 `result.reference`，不进入任务指令或机载观测。
- 相机的目标姿态和实测姿态分列。第三视角的取景指令只在 `frames.streams.overview.command_track`，不混入无人机动作。地标任务的语义悬停时长与实际停车确认时长分别保留；如编队转向，以 `result.terminal.effective_slot_targets_world_ned_m` 复算终点槽位误差。
- ZIP 的 `samples/<id>/` 与发布目录相同；取消视频只打包 episode 元数据与时序。ZIP 根目录另有公共文件清单和校验和，不包含复核人、批注或本机路径。

点位自动模式的 Type 02（E01/E02/E03）在 `result.reference.site_landmark` 中保留所选实例与三维点击点；E03 另带通过边界和初始左右坐标轴，`result.task_metrics` 带逐机通过名单。初始可见成员只表示实际机载几何验证通过，高层几何和完成真值不属于策略输入。旧手动到达任务不补写这些字段。

点位 M03/M06 在 `result.reference.site_motion` 中保留固定槽位、实测角度或逐机触地/上锁证据。发布时核对本案、点位、原子起止时刻与暂停时的逐机扫掠；M06 还核对原位落地记录，不用空中停稳替代。这些字段同样不属于策略输入。

## 数据集索引 `episodes.jsonl`

数据集根目录的 `episodes.jsonl` 是检索目录，不是审批凭证，也不提供逐帧训练标签。一行对应一次人工 Pass，`episode_dir` 相对数据集根目录。新归档仍是 `episode.json + video/`；历史归档的 `layout` 为 `legacy-manifest`，只读取原件，不迁移或重编码。索引不包含复核身份、备注、绝对路径、视频内容或 `result.reference`。

| 字段 | 含义 |
|---|---|
| `index_schema`, `episode_id`, `episode_dir`, `layout` | 索引版本 `multidrone-episode-index-v1`、唯一 ID、目录和实际磁盘布局（`episode-v1` 或 `legacy-manifest`）。 |
| `scene_id`, `task_id`, `template_id`, `agent_count` | 场景、原任务/模板编号、机数；没有记录的编号为 `null`。 |
| `joint_state_span_ns` | 所有无人机状态轨迹的**公共时间跨度**：最早结束时间减去最晚开始时间；不是视频时长或墙钟耗时。 |
| `fpv_frames_per_agent`, `has_recorded_rgb_schedule` | 各机载视频的帧数（不含复核视角），以及是否有实际记录的采样调度。旧协议为 `false` 时不据此推断丢帧。 |
| `command_ticks_with_velocity` | 下发非空速度指令的控制时刻数；不是帧数、单机动作数，也不为无指令的末帧补零。 |
| `scenario_family_id`, `split` | 只透传任务已记录的场景族与划分；未知分别为 `null`、`unassigned`，不会随机划分。不要直接编辑索引来分配 split：它是可重建的派生文件。 |

**保存和恢复。** 正式样本与复核证据提交后才更新索引。服务启动时及后续 Pass 时按目录补齐缺项；不可变样本复用已有行。按日期、ID 排序，先写同目录临时文件，再原子替换，读取者不需要加锁。独立重建和服务更新共享本地 `runs/` 目录锁，不锁采集器；若锁被占用或索引出错，审批仍返回 `status=saved, index_status=repair_required`，界面提示“样本已归档，数据集索引待修复”，**无需再次审批**。成功时 `index_status=ready`。正式样本、暂存复核和 ZIP 格式不变。

**重建和校验。** 在工作区根目录执行（需要项目 PyAV 环境，不启动工作台或 UE）：

```bash
.venv-airsim/bin/python datasets/multidrone_language/tools/rebuild_episode_index.py
.venv-airsim/bin/python datasets/multidrone_language/tools/rebuild_episode_index.py --check
```

可用 `--root <数据集目录>` 指定包含 `runs/` 和原始复核证据的根目录。`--check` 从归档重新生成预期内容进行对比，不写文件：退出码 0 表示一致，1 表示缺失或过期，2 表示无法读取/验证。重建不依赖旧索引；遇到同 ID 的不同样本、缺少人工 Pass/QA 证据或无效归档会报错，不发布部分结果。批量重建老格式需读取轨迹和视频头，建议在不需要频繁审批时执行。
