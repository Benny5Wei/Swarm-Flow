"""Start the review process in its code directory while keeping data under the current repo."""
import argparse
from ipaddress import IPv4Address
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile


def start(root, code, host, token, port=8416):
    for path in (root / "work_dirs/cofly-review/tasks.json", root / "work_dirs/cofly-review/videos.zip",
                 code / "tools/dashboard/review_sync.py"):
        if not path.is_file():
            raise SystemExit(f"缺少 {path}")
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind((host, port))
    sys.path.insert(0, str(code))
    from tools.dashboard.review_sync import REPO, ModelScope

    if token is not None:
        if not token:
            raise SystemExit("未收到 ModelScope 凭据，未启动服务")
        remote = ModelScope(token)
        try:
            remote.connect()
            owner = remote.api.whoami().username
        except Exception as exc:
            raise SystemExit(f"ModelScope 身份检查失败（{type(exc).__name__}）") from None
        if owner != REPO.split("/")[0]:
            raise SystemExit("ModelScope 账号与目标仓库不符")
    os.umask(0o077)
    run = Path(tempfile.mkdtemp(prefix="review-", dir=root / "work_dirs"))
    command = [sys.executable, "-u", "-m", "tools.dashboard.server", "--root", str(root),
               "--host", host, "--port", str(port)]
    if token:
        command.append("--modelscope-stdin")
    with (run / "review.log").open("xb") as log:
        process = subprocess.Popen(command, cwd=code, start_new_session=True, stdout=log, stderr=log,
                                   stdin=subprocess.PIPE if token else subprocess.DEVNULL)
    if token:
        with process.stdin:
            process.stdin.write(token.encode())
    (run / "review.pid").write_text(f"{process.pid}\n")
    print(f"副看板进程已启动，请检查服务是否就绪。PID {process.pid}，日志 {run / 'review.log'}")
    return process


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modelscope-stdin", action="store_true")
    args = parser.parse_args()
    ip = IPv4Address(os.environ.get("SWARM_FLOW_BOARD_IP", "127.0.0.1"))
    if ip.is_unspecified or ip.is_multicast:
        raise SystemExit("请指定当前节点的 IPv4 地址")
    code = Path(os.environ.get("SWARM_FLOW_REVIEW_CODE", ".")).resolve()
    token = sys.stdin.read().strip() if args.modelscope_stdin else None
    start(Path.cwd(), code, "127.0.0.1" if ip.is_loopback else "0.0.0.0", token)


if __name__ == "__main__":
    main()
