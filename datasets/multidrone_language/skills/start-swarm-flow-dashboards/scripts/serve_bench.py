"""Run the Bench console from the Swarm-Flow root, optionally on a trusted CFS network."""
from ipaddress import IPv4Address
import os
from pathlib import Path
import re
import sys


def scene_request(method, path, host, origin, board_host):
    """Only the configured board's own scene controls may write without accounts."""
    return (
        method == "POST"
        and host == board_host
        and origin == f"http://{board_host}"
        and (path in {"/api/selection-sessions", "/api/scene/start", "/api/scene/stop"}
             or re.fullmatch(r"/api/selection-sessions/SEL_[0-9a-f]{16}/(cancel|input)", path) is not None)
    )


def main():
    service = Path.cwd() / "datasets/multidrone_language/service"
    if not (service / "server.py").is_file():
        raise SystemExit("请在 Swarm-Flow 仓库根目录运行")
    sys.path.insert(0, str(service))
    import server

    ip = IPv4Address(os.environ.get("SWARM_FLOW_BOARD_IP", "127.0.0.1"))
    if ip.is_unspecified or ip.is_multicast:
        raise SystemExit("SWARM_FLOW_BOARD_IP 应为资源看板上的本机 IPv4 地址")

    class BenchServer(server.Server):
        def __init__(self, address, handler):
            super().__init__(("127.0.0.1" if ip.is_loopback else "0.0.0.0", address[1]), handler)

        def serve_forever(self, poll_interval=0.5):
            # The console creates its own allowed_hosts after binding the socket.
            self.allowed_hosts.add(f"{ip}:{self.server_port}")
            super().serve_forever(poll_interval)

    class BenchHandler(server.Handler):
        def body(self, limit=65536):
            data = super().body(limit)
            if self.remote_scene:
                if self.path == "/api/scene/start" and set(data) != {"preview_scene"}:
                    raise PermissionError("场景页仅允许预览")
                if self.path == "/api/scene/stop" and not data.get("preview_id"):
                    raise PermissionError("请指定当前预览")
                if self.path == "/api/selection-sessions" and data.get("mode") != "site_auto":
                    raise PermissionError("仅允许点位组选点")
            return data

        def dispatch(self, method):
            self.remote_scene = False
            if self.client_address[0] != "127.0.0.1" and method != "GET" and not self.server.app.accounts.enabled:
                self.remote_scene = scene_request(
                    method, self.path, self.headers.get("Host"), self.headers.get("Origin"),
                    f"{ip}:{self.server.server_port}",
                )
                if not self.remote_scene:
                    self.close_connection = True
                    self.json({"error": "该操作需要本地连接或授权账户"}, 403)
                    return
            super().dispatch(method)

    server.Server = BenchServer
    server.Handler = BenchHandler
    sys.argv[1:1] = ["--port", "8415"]
    server.main()


if __name__ == "__main__":
    main()
