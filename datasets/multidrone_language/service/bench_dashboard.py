"""Aggregate local and configured SSH workers for the read-only generation board."""
import json
from pathlib import Path
import re
import shlex
import subprocess
import threading
import time

import bench_snapshot


POLL_SECONDS = 8


def ssh_snapshot(node):
    command = ["ssh", "-T", "-oBatchMode=yes", "-oConnectTimeout=4", "-oStrictHostKeyChecking=yes",
               "-oClearAllForwardings=yes", "-oForwardAgent=no", "--", node["ssh_host"],
               "python3 - " + shlex.quote(node["data_root"])]
    result = subprocess.run(command, input=Path(bench_snapshot.__file__).read_text(encoding="utf-8"),
                            capture_output=True, text=True, timeout=15)
    if result.returncode:
        raise ValueError((result.stderr.strip().splitlines() or ["SSH 读取失败"])[-1][:240])
    data = json.loads(result.stdout)
    if not isinstance(data, dict) or not all(isinstance(data.get(key), list) for key in ("jobs", "gpus", "warnings")):
        raise ValueError("SSH 节点返回了无效的快照")
    return data


class BenchDashboard:
    def __init__(self, root):
        self.root = Path(root)
        self.lock = threading.Lock()
        self.nodes = {"local": {"id": "local", "label": "本机", "transport": "local"}}
        self.config_warnings = []
        config = self.root / "config/bench-nodes.json"
        if config.is_file():
            try:
                entries = bench_snapshot.object_at(config)["nodes"]
                if not isinstance(entries, list):
                    raise ValueError("nodes 应为数组")
                for entry in entries:
                    try:
                        ident, host, directory = entry["id"], entry["ssh_host"], entry["data_root"]
                        if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", ident) or ident in self.nodes
                                or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9@_.-]*", host)
                                or not Path(directory).is_absolute() or any(ord(c) < 32 for c in directory)):
                            raise ValueError("节点 ID、SSH 别名或绝对数据路径无效")
                        self.nodes[ident] = dict(id=ident, label=str(entry.get("label") or ident),
                                                 transport="ssh", ssh_host=host, data_root=directory)
                    except (TypeError, KeyError, ValueError) as exc:
                        self.config_warnings.append("SSH 节点配置 · " + str(exc))
            except (OSError, ValueError, KeyError) as exc:
                self.config_warnings.append("config/bench-nodes.json · " + str(exc))
        self.cache = {key: {"status": "connecting", "jobs": [], "gpus": [], "warnings": [], "updated_at": None}
                      for key in self.nodes}
        self.next_poll = {}
        self.pending = set()

    def refresh(self, ident):
        try:
            result = bench_snapshot.snapshot(self.root) if ident == "local" else ssh_snapshot(self.nodes[ident])
            update = {**result, "status": "online", "error": ""}
        except (ValueError, OSError, subprocess.SubprocessError) as exc:
            update = {"status": "offline", "error": str(exc)[:300]}
        with self.lock:
            self.cache[ident].update(update, checked_at=bench_snapshot.timestamp())
            self.next_poll[ident] = time.monotonic() + POLL_SECONDS
            self.pending.discard(ident)

    def view(self):
        with self.lock:
            due = [key for key in self.nodes if key not in self.pending and
                   time.monotonic() >= self.next_poll.get(key, 0)]
            self.pending.update(due)
        for key in due:
            if key != "local":
                threading.Thread(target=self.refresh, args=(key,), daemon=True).start()
        if "local" in due:
            self.refresh("local")
        with self.lock:
            nodes = [dict(self.cache[key], id=key, label=node["label"], transport=node["transport"])
                     for key, node in self.nodes.items()]
        return {"nodes": nodes, "warnings": self.config_warnings}

    def preview(self, day, instance):
        if (not re.fullmatch(r"\d{4}-\d{2}-\d{2}", day) or instance.startswith(".")
                or not instance or "/" in instance or "\\" in instance):
            raise FileNotFoundError("找不到实例预览")
        root = self.root.resolve()
        path = root / "runs" / day / instance / "start_finish.jpg"
        if path.resolve() != path or not (path.parent / "task.json").is_file():
            raise FileNotFoundError("找不到实例预览")
        return path
