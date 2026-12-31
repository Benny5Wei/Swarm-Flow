---
name: start-swarm-flow-dashboards
description: 配置、拉起、重启或检查 Swarm-Flow 的 Bench 主看板（8415）与 CoFly-S 视频评审副看板（8416）。适用于 CFS 换机、评审列表为空、视频打不开、主副看板嵌入或 ModelScope 同步状态异常。
---

# Swarm-Flow 主副看板

两项服务使用同一台主机。主看板按当前主机名加载副看板，副看板只允许指定的主看板端口嵌入。两个端口、前端回链和 `frame-ancestors` 必须匹配。

| 入口 | 用途 | 运行依据 |
| --- | --- | --- |
| `http://<IP>:8415/` | Bench 生成看板，嵌入评审进度和同步按钮 | `datasets/multidrone_language/service/server.py` |
| `http://<IP>:8416/` | 评审总览、按题筛选、题目和意见分开同步 | `tools/dashboard/server.py` |
| `http://<IP>:8416/review/` | 评审视频、时间点批注、保存并切题、导出 CSV | `work_dirs/cofly-review/` |

只问状态时只读检查。请求拉起时复用健康实例，只启动缺失服务。启动看板不需要分配 GPU、启动 UE、填写评语或向 ModelScope 发布数据。主服务启动会恢复已有队列，保留数据目录的独占锁。

## 1. 定位机器和版本

1. CFS 先用 `cfs-rtx-pool` 技能从当前 EVA 资源看板读取 `/api/snapshot`。核对快照时间、采集错误和使用限制，在 `tx_b14d` 选 `Running` 的 B14D 节点，使用本次返回的 IP 和 SSH 端口。优先检查原实例是否仍在该节点。不要将资源看板地址当成业务主机。
2. 经 SSH 进入目标节点的 Swarm-Flow 根目录，确认真实 CFS 路径。下面命令在该目录的 Bash 运行。令 `IP` 为选定节点 IP。仅本地验证时使用 `127.0.0.1`。只在有访问控制的可信内网开放服务，副看板允许写评审和发起同步。
3. 若远端尚无 skill，先将本技能目录按原相对路径复制到目标仓库，保留已有版本。再运行 [只读检查](scripts/check.py)。若某端口已有其他服务，保留该服务，换用两个端口都可用的节点。跨节点先排除旧实例仍在写共享目录。不要单独换一个端口。

```bash
root=$(pwd -P)
skill="$root/datasets/multidrone_language/skills/start-swarm-flow-dashboards"
py="$root/.venv-airsim/bin/python"
python3 "$skill/scripts/check.py" "${IP:?请设置当前节点 IP}"
```

核对 `/proc/<PID>/cwd`、启动模块、端口、`--root` 和日志位置。不要打印进程完整环境或任意命令行。核对当前发布代码。主看板前端的 `datasets/multidrone_language/frontend/bench/dashboard.js` 要有 `attachReviewBoard`。副看板应有 `tools/dashboard/{reviews.py,review_sync.py,templates/home.html}`。使用已核实的发布目录，避免用旧版构题页覆盖评审服务。

## 2. 准备环境

```bash
umask 077
export SWARM_FLOW_ROOT="$root" SWARM_FLOW_BOARD_IP="$IP"
export PYTHONDONTWRITEBYTECODE=1
export SWARM_FLOW_UE_STARTUP_TIMEOUT_SECONDS="${SWARM_FLOW_UE_STARTUP_TIMEOUT_SECONDS:-3600}"
mkdir -p "$root/work_dirs"
```

缺环境时在目标节点按 `datasets/multidrone_language/service/requirements.txt` 创建或补齐项目虚拟环境，优先用 `uv`。例如在新工作区运行 `uv venv --python 3.12 .venv-airsim` 后执行 `uv pip install --python "$py" -r datasets/multidrone_language/service/requirements.txt`。保留已有环境。若依赖装在单独目录，只在相应服务进程中将它加入 `PYTHONPATH`。外网安装与 ModelScope 访问在执行命令的远端 shell 载入团队共享代理，内网检查直连。

## 3. 按需启动

### 主看板

[主看板入口](scripts/serve_bench.py) 复用原生服务的锁、账号和关闭流程。原生服务默认监听本机 8765，这个入口默认使用 8415。指定节点 IP 后放行该 Host。未启用账号时，远程写入只接受指定 IP 和端口的同源场景预览、点位组启动、操作和取消。仅在受信内网使用，启用账号后沿用原有权限。其余写操作仍需本地连接或授权账户。

无桌面的 CFS 节点使用 [BrowserPicker](../../ue/BrowserPicker/BrowserPicker.uplugin) 和 UE 离屏渲染。已有与本机引擎匹配的独立插件时直接将 `SWARM_FLOW_PICKER_PLUGIN` 指向其绝对路径。首次编译需项目原有 ManualSceneSelection 的 Linux 编译响应文件和对应引擎工具链。在仓库根目录执行以下命令，保留生成的插件目录供后续重启。

```bash
picker_dir=$(mktemp -d "$root/work_dirs/browser-picker-XXXXXXXX")
cp -a datasets/multidrone_language/ue/BrowserPicker "$picker_dir/"
"$py" "$picker_dir/BrowserPicker/build.py"
export SWARM_FLOW_PICKER_PLUGIN="$picker_dir/BrowserPicker/BrowserPicker.uplugin"
```

有本机桌面且要直接在 UE 窗口操作时，取消设置该变量。两种方式均使用下方命令启动。

```bash
"$py" -c 'import av, cosysairsim, PIL, numpy, tornado, cv2'
run=$(mktemp -d "$root/work_dirs/bench-XXXXXXXX")
nohup "$py" -u "$skill/scripts/serve_bench.py" \
  </dev/null >"$run/bench.log" 2>&1 &
echo "$!" >"$run/bench.pid"
```

### 副看板

零特权评测读取 `tools/cofly_eval/results/<run_key>/summary.json` 与同目录的 `eval_video.mp4`。每个模型与任务的组合使用独立目录。同步只发布已完成的零特权评分摘要和回放，远端 `cofly-s/evals.json` 指向对应的 `eval-videos-*.zip`。评测下载会先备份同名结果，保留其他目录。

先查 `$root/work_dirs/cofly-review/`。本地 `tasks.json` 是题目数组，`video_file` 与 `videos.zip` 内的 MP4 名逐项对应。新版题号形如 `L2-7-S1`。从 ModelScope 恢复时，远端 `cofly-s/tasks.json` 外层是对象，取 `tasks` 数组，移除每题已生成的 `version`（否则重算版本会使原评审失配）。按 `video_archive` 获取原包，保存为 `videos.zip`。先在临时目录比对重算后的题号、版本和视频名，确认一致再用于新部署。保留已有的 `reviews.json` 和 `sync-state.json`。公开版评审意见省略了姓名，无法直接替代内网原件。

[启动脚本](scripts/start_review.py) 从当前仓库读取数据，在 `SWARM_FLOW_REVIEW_CODE` 下运行 `tools.dashboard.server`，显式传入原仓库的 `--root`。保留它打印的 PID 和日志路径。下面两种方式只选一种。

**目标节点已有 SDK 授权，或只做内网评审**。在目标节点执行。若副看板有独立发布目录，先设置 `SWARM_FLOW_REVIEW_CODE` 为该目录的绝对路径。例如运行目录内的 `deps` 可能已安装 `modelscope-hub`。

```bash
export SWARM_FLOW_REVIEW_CODE=${SWARM_FLOW_REVIEW_CODE:-"$root"}
if [ -d "$SWARM_FLOW_REVIEW_CODE/deps" ]; then
  export PYTHONPATH="$SWARM_FLOW_REVIEW_CODE/deps${PYTHONPATH:+:$PYTHONPATH}"
fi
"$py" "$skill/scripts/start_review.py"
```

**仅发起端有 SDK 授权**。在发起端设置 `IP`、`ssh_port`、`remote_root`，可选 `remote_code` 指定不同的副看板发布目录。发起端加载团队共享代理，确保 `https_proxy` 是无认证信息的共享地址。以下命令在内存读取 SDK 授权，通过 SSH 标准输入传递。目标节点先检查身份再启动，令牌不入参数、文件或日志。不要开启命令跟踪。

```bash
export IP ssh_port remote_root remote_code
.venv-airsim/bin/python - <<'PY'
import os, shlex, subprocess
from ipaddress import IPv4Address
from urllib.parse import urlsplit
from modelscope_hub.config import HubConfig

ip = str(IPv4Address(os.environ["IP"]))
root = os.environ["remote_root"]
code = os.getenv("remote_code") or root
proxy = os.environ["https_proxy"]
if not urlsplit(proxy).hostname or urlsplit(proxy).username is not None:
    raise SystemExit("请先加载无认证信息的共享代理")
token = HubConfig().token
if not token:
    raise SystemExit("发起端缺少 ModelScope 授权")
args = ["env", f"SWARM_FLOW_BOARD_IP={ip}", f"SWARM_FLOW_REVIEW_CODE={code}",
        f"PYTHONPATH={code}/deps", "PYTHONDONTWRITEBYTECODE=1",
        *[f"{k}={proxy}" for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY")],
        ".venv-airsim/bin/python",
        "datasets/multidrone_language/skills/start-swarm-flow-dashboards/scripts/start_review.py",
        "--modelscope-stdin"]
subprocess.run(["ssh", "-T", "-p", os.environ["ssh_port"], f"hadoop-aipnlp@{ip}",
                f"cd {shlex.quote(root)} && {shlex.join(args)}"], input=token.encode(), check=True)
PY
```

## 4. 验收与恢复

- 在 8415 的 `/#scenes` 检查场景可用状态。获准操作时，在空闲节点加载场景，核实全景和三路机载画面并关闭预览。在 `/#sites` 进入 UE 选点，确认会话从 `loading` 切换到 `selecting`。浏览器模式需确认画面、按 P 锁定与地标点击均生效。测试结束点“结束选点”，不要保存测试点位。若返回 403，核对地址栏与 `SWARM_FLOW_BOARD_IP`、8415 端口、Origin 和账户权限。
- 在运行节点和实际访问端分别执行 `python3 "$skill/scripts/check.py" "$IP"`。单独检查可加 `--only bench` 或 `--only review`。脚本只发 GET，核对健康、端口联动、当前版本进度、首条 MP4 的 HTTP 206 分段读取及三路同步状态。账号模式下用已登录浏览器核验主看板。
- 等待首次视频解包，按需查看本次日志末尾。页面正常后，从 8415 确认嵌入区可见，进入 8416 评审，播放并拖动一段视频，检查回链。历史意见不计入当前版本。报告可访问链接、题目数和实际验证范围。
- `GET /api/sync` 显示缓存状态，不能证明当前凭据有写权限。需要最新结果时点击“检查全部”，或向 8416 的 `/api/sync` 以 JSON POST `{"kind":"all","action":"check"}`，等三路退出 `checking`。检查结果与发布分开。用户明确要求发布时，按需单独选择 `tasks`、`reviews` 或 `evals` 并使用 `upload`。目标 `bennywei/swarm-flow_temp` 为公开数据集，评语正文会公开。出现 `conflict` 时先核对远端与本地差异。
- 重启前确认 PID、端口、仓库和数据根匹配。检查主看板 `/api/health` 的 `any_busy`、`selection_id` 和队列，确认无活动作业、导出或选点。副看板确认无检查、上传和正在保存的意见。只对本次授权范围内的目标进程发 SIGTERM，等释放端口后再启动。保留 `system/console/service.lock`。健康实例、其他用户进程和原有数据均不动。
