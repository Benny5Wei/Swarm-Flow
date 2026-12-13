"""Review packaging tests use synthetic records, not semantic quality labels."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
from prepare_visual_instruction_review import prepare, sha, write
from test_visual_instruction import request, observation, FixtureBackend
from visual_instruction import decompose

class BlindReviewPackTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
        self.record=self.root/'VI_synthetic_only';self.record.mkdir();self.output=self.root/'blind-pack'
        r=request();r['source']={'type':'live_scene_rgb'};obs=observation();obs['evidence']['scene_id']='test-fixture-scene'
        for name,im in obs['images'].items():
            path=self.record/(name+'.input.png');im.save(path);obs['evidence']['frames'][name]['png_sha256']=sha(path)
        write(self.record/'request.json',r);write(self.record/'input-evidence.json',obs['evidence'])
        write(self.record/'result.json',decompose(r,obs,FixtureBackend()))
        write(self.record/'evidence-index.json',{'files_sha256':{p.name:sha(p) for p in self.record.iterdir() if p.is_file()}})
    def run_pack(self):return prepare([self.record],self.output)
    def test_blind_public_inputs_only_and_no_approval(self):
        rows=self.run_pack();self.assertEqual(rows[0]['split'],'development')
        self.assertFalse(list((self.output/'reviewer').rglob('*prediction*')))
        text=''.join(p.read_text() for p in (self.output/'reviewer').rglob('*.json'))
        self.assertNotIn('selected_candidate_id',text);self.assertNotIn('raw_model_output',text)
        ready=json.loads((self.output/'acceptance-readiness.json').read_text());self.assertFalse(ready['research_accepted']);self.assertIsNone(ready['approved_thresholds'])
        labels=json.loads((self.output/'reviewer/annotations-template.json').read_text())['annotations']
        self.assertTrue(all(x['annotator_id'] is None and x['solvability'] is None for x in labels))
    def test_tampered_result_fails_before_output(self):
        (self.record/'result.json').write_text('{}')
        with self.assertRaises(ValueError):self.run_pack()
        self.assertFalse(self.output.exists())
    def test_same_record_not_double_counted(self):
        with self.assertRaises(ValueError):prepare([self.record,self.record],self.output)
    def test_existing_output_never_overwritten(self):
        self.output.mkdir()
        with self.assertRaises(ValueError):self.run_pack()
    def test_missing_indexed_image_fails(self):
        p=self.record/'evidence-index.json';index=json.loads(p.read_text());del index['files_sha256']['Drone1.input.png'];write(p,index)
        with self.assertRaises(ValueError):self.run_pack()
    def test_output_cannot_contaminate_source(self):
        with self.assertRaises(ValueError):prepare([self.record],self.record/'bad-output')

if __name__=='__main__':unittest.main()
