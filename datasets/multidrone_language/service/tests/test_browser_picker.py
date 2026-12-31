"""Exercise the CFS browser picker boundary without starting the engine."""
import importlib.util
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from picker_display import interact, validate_event
from runtime import SCENES, launch_args_for

entry = Path(__file__).resolve().parents[2] / 'skills/start-swarm-flow-dashboards/scripts/serve_bench.py'
spec = importlib.util.spec_from_file_location('bench_entry', entry)
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


class BrowserPickerTests(unittest.TestCase):
    def test_only_same_origin_scene_controls(self):
        host = '192.0.2.1:8415'
        origin = 'http://' + host
        base = '/api/selection-sessions'
        session = base + '/SEL_0123456789abcdef'
        for path in (base, session + '/input', session + '/cancel', '/api/scene/start', '/api/scene/stop'):
            self.assertTrue(bench.scene_request('POST', path, host, origin, host))
            self.assertFalse(bench.scene_request('POST', path, host, None, host))
            self.assertFalse(bench.scene_request('POST', path, host, 'https://example.com', host))
            self.assertFalse(bench.scene_request('DELETE', path, host, origin, host))
        for path in (session + '/commit', '/api/collections', '/api/auth/users', base + '/../input'):
            self.assertFalse(bench.scene_request('POST', path, host, origin, host))

    def test_offscreen_only_for_browser_picker(self):
        with TemporaryDirectory() as folder:
            plugin = Path(folder) / 'BrowserPicker.uplugin'
            plugin.touch()
            with patch.dict(os.environ, SWARM_FLOW_PICKER_PLUGIN=str(plugin)):
                args = launch_args_for(SCENES['citysample'], 'settings', 'log', selection_request=plugin.parent / 'request')
                self.assertIn('-RenderOffscreen', args)
                self.assertIn(f'-BrowserPickerDir={plugin.parent}', args)
                self.assertNotIn('-windowed', args)
                self.assertNotIn('-EnablePlugins=BrowserPicker', launch_args_for(SCENES['citysample'], 'settings', 'log'))

    def test_bounded_commands_and_pending_input(self):
        for event in ({'x': -1, 'y': 0}, {'dx': 5000, 'dy': 0}, {'key': 'F12'}, {'key': 'p', 'extra': 0}):
            with self.assertRaises(ValueError):
                validate_event(event)
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            interact(directory, {'key': 'p'})
            with self.assertRaises(ValueError):
                interact(directory, {'key': 'w'})
            self.assertEqual(json.loads((directory / 'input.json').read_text()), {'key': 'p'})
