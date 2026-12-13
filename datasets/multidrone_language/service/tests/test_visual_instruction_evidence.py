"""Display-integrity tests use synthetic RGB only, not perception accuracy."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PIL import Image
from visual_instruction import InstructionError, decompose
from visual_instruction_evidence import persist_preview, record_rgb, freeze_preview
from test_visual_instruction import request, observation, FixtureBackend


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.req = request('A')
        self.obs = observation()
        for name, image in self.obs['images'].items():
            self.obs['evidence']['frames'][name]['rgb_sha256'] = hashlib.sha256(image.tobytes()).hexdigest()
        result = decompose(self.req, self.obs, FixtureBackend())
        self.result = persist_preview(self.root, self.req, self.obs, result)
        self.ident = self.result['diagnostic_record_id']
        self.dir = self.root / 'system/visual_instructions' / self.ident

    def test_frozen_images_and_contract_implementation(self):
        self.assertTrue(record_rgb(self.root, self.ident, 'Drone1').startswith(b'\x89PNG'))
        for name in ('visual_task_contract.py', 'visual_instruction_evidence.py'):
            self.assertTrue((self.dir/'implementation'/name).is_file())
        self.assertFalse(self.result['execution_authorized'])

    def test_no_arbitrary_paths_or_other_camera(self):
        for ident, vehicle in [('../'+self.ident, 'Drone1'), (self.ident, '../Drone1'),
                               (self.ident, 'overview'), (self.ident, 'depth'),
                               (self.ident, 'Drone4'), ('VI_0123456789abcdef', 'Drone1')]:
            with self.subTest(ident=ident, vehicle=vehicle), self.assertRaises(InstructionError):
                record_rgb(self.root, ident, vehicle)

    def test_changed_image_rejected_even_if_index_is_rewritten(self):
        Image.new('RGB', (64,64), 'white').save(self.dir/'Drone1.input.png')
        with self.assertRaisesRegex(InstructionError, '哈希'):
            record_rgb(self.root, self.ident, 'Drone1')
        freeze_preview(self.dir)
        with self.assertRaisesRegex(InstructionError, '模型 RGB'):
            record_rgb(self.root, self.ident, 'Drone1')

    def test_changed_result_and_symlink_rejected(self):
        (self.dir/'result.json').write_text('{}')
        with self.assertRaisesRegex(InstructionError, '哈希'):
            record_rgb(self.root, self.ident, 'Drone1')
        (self.dir/'evidence-index.json').rename(self.root/'index.json')
        (self.dir/'evidence-index.json').symlink_to(self.root/'index.json')
        with self.assertRaisesRegex(InstructionError, '符号链接'):
            record_rgb(self.root, self.ident, 'Drone1')

    def test_sequence_only_displays_bound_seed_frame(self):
        seqid = 'VIS_0123456789abcdef'
        path = self.dir.parent/seqid
        frames = path/'frames/00000000'
        frames.mkdir(parents=True)
        for name, image in self.obs['images'].items():
            image.save(frames/(name+'.png'))
        seq = {'schema':'rgb-instruction-sequence-preview-v1',
               'sequence_request':{'frame_indices':[0,1]}, 'seed_preview':self.result}
        (path/'result.json').write_text(json.dumps(seq))
        freeze_preview(path)
        self.assertTrue(record_rgb(self.root, seqid, 'Drone1').startswith(b'\x89PNG'))


if __name__ == '__main__':
    unittest.main()
