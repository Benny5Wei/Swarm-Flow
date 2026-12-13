"""Unix-domain observation server shared by live and fixture host readers."""
from __future__ import annotations

import os
from pathlib import Path
import socket
import stat
from typing import Iterable

try:
    from .protocol import ShadowFrame
except ImportError:  # direct script execution
    from protocol import ShadowFrame


def serve_frames(socket_path: str, frames: Iterable[ShadowFrame]) -> int:
    path = Path(socket_path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(str(path.parent), 0o700)
    if path.exists() or path.is_socket():
        mode = path.lstat().st_mode
        if not stat.S_ISSOCK(mode):
            raise RuntimeError("refusing to replace non-socket path: %s" % path)
        path.unlink()
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        server.bind(str(path))
        os.chmod(str(path), 0o600)
        server.listen(1)
        connection, _ = server.accept()
        count = 0
        try:
            for frame in frames:
                connection.sendall(frame.to_json_line())
                count += 1
        finally:
            connection.close()
        return count
    finally:
        server.close()
        if path.exists() and path.is_socket():
            path.unlink()
