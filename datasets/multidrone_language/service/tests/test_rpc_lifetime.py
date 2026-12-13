"""Descriptor lifecycle tests. Only the ping RPC against an ephemeral test socket."""
import asyncio
import os
import socketserver
import threading
import unittest
from pathlib import Path
import sys
import msgpack
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import runtime


class Ping(socketserver.BaseRequestHandler):
    def handle(self):
        decoder = msgpack.Unpacker(raw=False)
        while data := self.request.recv(1024):
            decoder.feed(data)
            for _, seq, method, _ in decoder:
                if method != 'ping':
                    raise AssertionError(method)
                self.request.sendall(msgpack.packb([1, seq, None, True]))


class RpcLifetimeTests(unittest.TestCase):
    def test_ping_releases_fds_on_success_and_exception(self):
        with socketserver.TCPServer(('127.0.0.1', 0), Ping) as endpoint:
            worker = threading.Thread(target=endpoint.serve_forever, daemon=True)
            worker.start()
            try:
                previous = asyncio.get_event_loop()
                baseline = len(os.listdir('/proc/self/fd'))
                with patch.object(runtime, 'PORT', endpoint.server_address[1]):
                    for i in range(40):
                        try:
                            with runtime.managed_client(timeout=2) as c:
                                self.assertTrue(c.ping())
                                if i % 2:
                                    raise ValueError('test failure')
                        except ValueError as error:
                            self.assertEqual(str(error), 'test failure')
                self.assertIs(asyncio.get_event_loop(), previous)
                self.assertLessEqual(len(os.listdir('/proc/self/fd')), baseline+1)
            finally:
                endpoint.shutdown()
                worker.join()
