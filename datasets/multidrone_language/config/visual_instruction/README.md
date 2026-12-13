# 视觉指令拆解输入示例（仅预览）

`bypass_left_house_F.json`/`_A.json` 是语义接口示例，不是可飞任务或已接受训练样本。
F 中横队槽位、0.2m 容差和指令时刻 yaw=0 仅演示字段，必须替换为实际已确认当前合同；本模块不凭历史初始位置猜当前队形。
示例明确选定 Drone1 相机0作为左右参照，并显式指定完成后保持；这些是上下文输入，不是模型自行假设。
`frame_index=300` 仅为历史 FPV 帧索引。不同 episode 需先查看实际帧内容；不能保证一定有可辨识房屋。
也可改为 `{"type":"rgb_packet","capture_id":"00000001"}` 读取现有经过审计的 RGB 包；fleet 必须覆盖该包的全部飞机。

HTTP: POST `/api/visual-instructions/decompose`，body 为 `{ "episode_id": "UI_…", "request": <上述对象> }`。
该路由仅返回诊断，不创建样本、不启动场景/飞行；部署新源码需要在采集空闲时按既有流程重载服务。
CLI 见 `service/VISUAL_INSTRUCTION.md`。HTTP/CLI 均不会读取深度、overview 或目标真值。


当前默认后端为固定版本 7B 模型和三阶段受限 JSON 协议，详见 `service/VISUAL_INSTRUCTION.md`。
实时模式改用 `source={"type":"live_scene_rgb"}`，POST `/api/visual-instructions/live-decompose`，body **只有** `{"request":<对象>}`，不要附带 episode_id。需要 operator/admin；必须先由同一服务加载并暂停场景，不会接管外部仿真。
`development_diagnostic_suite.json` 是单一历史场景开发诊断，不是冻结独立验收。示例 F 合同不可充当当前真实编队；缺失时应保留澄清状态。
