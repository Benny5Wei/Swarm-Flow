# 本地采集工作台（workspace-v1）

## 使用入口与能力边界

服务仍只绑定 **127.0.0.1**。页面与 API 必须由 `service/server.py` 同源提供，不能单独起静态文件服务器。

| 入口 | 功能 |
|---|---|
| `/` | 原始场景与单条采集、实时预览；新增 F/A 草稿、导入导出、命名配置、空间计划预览、实际任务参数分区 |
| `/workspace/#data` | 服务端检索/筛选/分页/标签/统计、多机视频同步复核、轨迹/点云/高度、QA 证据、批注/时间点、人工 Pass/Fail、只读决策历史 |
| `/workspace/#batches` | A/F 目录准备/导入、历史 CLI 批次只读、完整请求和计划查看、显式安全审核、串行启动/边界暂停/立即停止/续跑/显式派生 |
| `/workspace/#expert` | 固定专家遥测预设启动/停止、状态和文件下载；隔离 Blocks 41471，**没有 RGB** |
| `/workspace/#templates` | F/A 基础模板、命名配置、400 项语义目录、选择转为批次或单条草稿 |
| `/workspace/#diagnostics` | 占用者、来源、真实已提交参数、固定路径日志尾部、受信任评测适配器选择 |
| `/workspace/#accounts` | 可选本地账号，管理员/操作员/审核员/只读角色 |
| `/evaluation/` | 保留冻结、公平三角色协议和四阶段审核；新增可视草稿编辑、全量报告、分组比较与分布、3D/侧视/高度 |

**没有补造的能力**：任意自然语言规划、学习策略/权重、真实三策略环境、任意任务判据、多场景任意路线实飞成功、墙钟 30 FPS、自动人工 Pass。评测仍以真实适配器能力和 `centroid_goal` 为界；普通 A 受控运动、专家 telemetry 和真实三策略评测不是同一种能力。

## 数据与复核

- 统计与检索在服务端完成。QA 通过与人工 Pass 分开计数；缺失 QA 不显示为通过。
- 勾选可跨页。**有勾选时按全部勾选 ID 导出，不再与当前筛选取交集**；没有勾选时导出当前筛选全部元数据。
- JSON 保留原始字符串；CSV 对可能的电子表格公式前缀加单引号，避免公式执行。
- 多路 MP4 以采集仿真时间原点同步；有缺失/损坏的视频明确显示错误，不生成替代画面。
- 轨迹分别按无人机确定性抽样，常规点预算 24000，另外保留各机首尾点和阶段边界。采样点数和原始点数同时显示，完整 CSV 可下载。
- 机间最小距离从**完整原始 CSV 同时刻组**计算，不从抽样图计算，也不宣称连续路径安全。最近障碍距离不冒充机体净距。缺失证据保持空值。
- 位置使用世界局部 NED；高度 `-z` 相对 NED 原点，**不是离地高度 AGL**。障碍点云只表示已观测部分。
- 备注保存不修改 QA 或审批状态。批注采用 `revision` 乐观锁；过期提交返回 409。带版本的人工决策再次校验版本，防止覆盖并发审核。
- 认证模式下审核身份来自服务端会话，不能通过请求字段伪造。所有写动作留审计。
- Pass 仍调用原 `Store.approve` 的 QA/视频尺寸/帧数/完整产物/无原始帧门禁，没有“强制通过”。
- Fail 需要网页人工确认和原因；删除暂存媒体后，身份、原因、备注、标签、时间点和 QA 决策审计保留。历史旧客户端无原因的记录如实显示“未提供”，不伪造历史身份。
- 决策历史只读；已归档后更新批注不会改写原 Pass 决策。

### ZIP 导出

显式选 1–10 个**人工 Pass 的正式归档样本**，选择是否包含成品 MP4。服务后台一次只准备一个 ZIP，原文件总量最多 4 GiB、20000 个文件；生成后必须仍有 10 GiB 可用空间。活动采集/场景/批次/评测期间拒绝新建大包，不影响普通元数据/单文件下载。

只包含 JSON/JSONL/CSV/MP4，拒绝符号链接、越界路径或含逐帧图像的异常归档。包含逐文件 SHA-256、导出清单和当前批注快照。生成时检查源证据尺寸/修改时间，不修改源文件。生成失败仅清理自己的临时 ZIP。下载使用浏览器原生文件下载而不是把 4 GiB Blob 装入页面内存。

文件位于 `system/console/exports/`，仅本人或管理员能查询下载，保留一小时。服务重启会失去临时下载状态；可重新导出，旧文件在后续清理时删除。它不是长期备份仓库。

## 批次安全与恢复

1. 准备清单只验证目录、源码和编译指纹，不启动 UE，也不等于场地审核。
2. 浏览全部有序 case、出生点、指令和执行计划；在真实场地勘察后填写审核人、证据和显式勾选。
3. 提交审核必须含匹配的完整清单 SHA-256、全部有序 case ID、明确 `confirmed=true`、带时区且非未来的时间及证据。
4. 批次持有同一 App 运行锁，单条采集、场景、专家、评测均不能抢占。内部所有权是服务端对象，不接受 HTTP 伪造 token。
5. “本条完成后暂停”发生在下一条提交意图落盘之前；未开始条目保持可续跑。
6. “立即停止”只停止本工作台所属任务；当前样本保留中断/不完整证据，不自动 Pass。
7. 失败、超时、中断、提交不明条目不静默重试。必须显式派生“未开始”或“失败”新批次，保留旧批次失败，并重新安全审核。
8. 历史 CLI 批次只读，网页不向无法证明所有权的外部进程发信号。
9. 单条预算 60–86400 秒，批次预算 60–172800 秒；批次预算从原状态创建时间起算，暂停时间仍计入。需要新预算时显式派生剩余条目，不改旧时钟。

### 冻结目录兼容性

`handoffs/AF_200_spawn_20261023/source_snapshot.json` 和生成文件哈希均未重写。`tools/console_compatibility_20261024.json` 是固定版本的窄兼容记录：

- 仅允许原快照中 `service/server.py`、`frontend/app.js`、`frontend/README.md` 的三个精确旧→新哈希。
- 必须匹配原冻结快照 SHA-256，并覆盖所有固定加载控制台模块及 `auto_collect.py` 的精确依赖哈希。
- 规划器、运行时、标定、场地配置、研究规格、指令目录仍要求原始哈希，绝不适用此例外。
- 任意额外例外、缺依赖、旧/新哈希不匹配或后来编辑文件，都拒绝准备/执行；没有 HTTP 覆盖路径或“跳过校验”选项。
- 这是软件兼容说明，不是安全审核，也不能把失败采集改成通过。后续改动必须重新审查兼容性并验证，而不是改冻结目录。

## 账号与权限

| 权限 | admin | operator | reviewer | viewer |
|---|---|---|---|---|
| 看数据、诊断、回放、元数据/ZIP/报告导出、草稿结构校验 | 是 | 是 | 是 | 是 |
| 场景/单条/批次/专家/评测运行、冻结、命名配置写操作 | 是 | 是 | 否 | 否 |
| 批注、Pass/Fail | 是 | 否 | 是 | 否 |
| 账户、受信任适配器切换 | 是 | 否 | 否 | 否 |

默认无账户是**本机免登录管理员模式**，不要将它对外公开。首个账户创建后自动启用认证。`--require-auth` 在无账户时也拒绝访问业务数据，不能通过网页匿名抢注管理员。用交互式 `--bootstrap-admin USER` 初始化；密码不放命令行。

```bash
.venv-airsim/bin/python datasets/multidrone_language/service/server.py \
  --port 8765 --require-auth --bootstrap-admin admin
```

初始化时先停止旧服务，不能同时操作同一 data-root。密码 12–256 字符，PBKDF2-SHA256 600000 次、独立随机盐；账户文件权限 0600。会话仅在内存中，最长 8 小时，HttpOnly + SameSite=Strict，退出/账户修改/重启会失效。限制登录失败次数；不能停用/降级最后一个有效管理员。

Host/Origin 校验保留。拒绝/未消费请求体的连接会关闭，避免把密码请求体解析成下一条请求日志。没有任意文件读写/命令执行 API。服务日志与审计仅用于本地责任追踪，不是防拥有主机写权限者篡改的合规审计系统。

远程访问优先通过到同一 8765 本机端口的 SSH 隧道，不自动开放监听。HTTPS 反向代理必须由运维显式配置保留允许的 Host/Origin，并使用 `--secure-cookie`；本变更不交付公网反向代理或 TLS 自动化。启用账号后外部 CLI 不能继续走免登录 API，可使用工作台内置批次；本实现没有添加绕过认证的自动化账户。

## 真实评测适配器

保留 `--evaluation-adapter trusted_module:factory`，或使用 `--evaluation-registry /absolute/trusted-registry.json`。注册表必须由主机管理员本地维护：

```json
{"adapters":[{"id":"deployment-policy-set","label":"真实部署策略组","factory":"your_trusted_module:create_adapter","description":"仅在实际模块和三策略权重已部署后配置"}]}
```

这只是格式说明，不提供假策略。切换仅在无活动任务时由管理员选择注册 ID；网页不接受 factory 字符串或代码。配置错误显示原因；缺环境/策略/权重时保持不可执行。

## 新 API 概览

所有业务 GET/HEAD 都受认证保护（启用认证时）；角色在服务端检查，隐藏按钮不是安全边界。JSON 请求必须为对象。

- `GET /api/auth/status`，`POST /api/auth/login|logout`，`GET|POST /api/auth/users`
- `GET /api/console/dataset`：q/status/scene/class/quality/tag/after/before/sort/page/page_size
- `POST /api/console/export`：format=json|csv，filters 或 ids；仅元数据
- `POST /api/console/exports`：ids、include_video；异步 ZIP
- `GET /api/console/exports/{EXPORT_id}`、`GET .../download`
- `GET /api/console/reviews`：q/decision/page/page_size，只读历史
- `GET|POST /api/console/samples/{UI_id}/annotation`，`GET .../replay`
- `GET|POST /api/console/templates`，`DELETE .../{TPL_id}`
- `GET /api/console/catalog`，`POST .../request`（仅编译草稿）
- `GET /api/console/diagnostics`：固定白名单日志
- `GET|POST /api/console/batches`，`GET .../{id}`，`POST .../{id}/start|pause|stop|derive`
- `GET /api/evaluation/adapters`，`POST /api/evaluation/adapter|validate|report`

原始 API 保留。HTTP 400=请求/结构/校验错误，401=未登录/失效，403=权限/来源，404=不存在，409=占用/版本冲突/尚不可操作。报告/编译请求也不会自动飞行。

## 运维与验收

Python 路由变化必须重启服务；静态文件直接从磁盘提供，不需要 npm 构建。不要在运行任务时覆盖部署/重启。重启会结束服务拥有的空闲 UE 场景；不可误以为只是刷新网页。

1. 备份当前源码、账号和 console 状态；不移动或清理真实失败样本。
2. 用临时 data-root 和内存测试适配器运行离线/浏览器回归，禁止把测试 `FakeAdapter` 注册到生产。
3. 只读查看 health、批次状态和进程，确认无活动任务/外部自动采集。
4. 经确认后重启同一 loopback 服务；核对 `console_version=workspace-v1`、静态哈希和新路由。
5. 上线检查只读取页面/API，不自动起飞、不自动审批、不自动重试旧失败批次。

原审计是变更前快照，不是实时状态。最新实施/验证记录见 `frontend/IMPLEMENTATION_2026-10-24.md` 与 `system/validation/console-workspace-20261024/`；真实模型/环境接入需要独立验收。

### 2026-10-25：批次 QA 失败策略

`POST /api/console/batches/<id>/start` 新增 `qa_failure_policy: "halt" | "continue"`
（默认 halt，非法值拒绝启动）。工作台“人工安全审核与受控执行”中可选择策略；开始确认框明确显示
失败是停批还是保留后继续。运行后策略锁定，续跑必须提交原策略和新的有效安全审核。

continue 不改变单条避障/降落/碰撞或视频 QA 检查。有效负向终态样本保留为 `auto_qa_failed`，
继续下一条；报告缺失/矛盾、未知归属、网络失败、任务未释放和预算超限依旧停批。
完成摘要显示 QA 通过、QA 失败和已完成数量；完成不代表全部合格，全部样本仍需人工筛选。
暂停后可以跳过已封装的失败样本续跑；旧 halt 批次应派生未开始条目，原历史不改写。

`batch_timeout_s` 允许60–604800秒（最长7天），默认86400秒；
`episode_timeout_s` 仍为60–86400秒，默认10800秒。策略和预算写入批次记录及启动审计事件。
