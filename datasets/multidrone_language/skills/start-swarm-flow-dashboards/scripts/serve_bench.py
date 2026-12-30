"""Run the Bench console from the Swarm-Flow root, optionally on a trusted CFS network."""
from ipaddress import IPv4Address
import os
from pathlib import Path
import sys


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
        def dispatch(self, method):
            if self.client_address[0] != "127.0.0.1" and method != "GET" and not self.server.app.accounts.enabled:
                self.send_error(403, "Use a local SSH tunnel or an authenticated account for writes")
                return
            super().dispatch(method)

    server.Server = BenchServer
    server.Handler = BenchHandler
    sys.argv[1:1] = ["--port", "8415"]
    server.main()


if __name__ == "__main__":
    main()
