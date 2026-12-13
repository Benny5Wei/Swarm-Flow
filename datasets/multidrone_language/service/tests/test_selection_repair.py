"""Regression for stale picker binaries and recoverable, unverified inputs."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from types import SimpleNamespace
import numpy as np

from manual_selection import SelectionStore, prepare_ue_request, write_json
from selection_plugin import file_hash, source_hashes, verify_plugin
from test_manual_selection_contract import selection_fixture


class SelectionRepairTests(unittest.TestCase):
    def test_failed_search_diagnostics_use_real_spawn_not_planar_grid_height(self):
        from selection_preview import endpoint_geometry
        from formation_motion import FormationMotion
        names = ['Drone1','Drone2','Drone3']
        slots = np.array([[-1.,-2.,0.],[2.,0.,0.],[-1.,2.,0.]])
        positions = {n: s for n, s in zip(names, slots)}
        nav = SimpleNamespace(names=names, goal=np.array([10.,0.,3.]),
                              motion=FormationMotion(slots,0.), required_course=None)
        class MeasuredFixture:
            def query(self, checks):
                # Synthetic: endpoints at the resolved lower plane collide;
                # the actual higher spawn is free. Not real flight evidence.
                return [{'blocked': c['start_world_ned_m'][2] > 2.,
                         'start_penetrating': c['start_world_ned_m'][2] > 2.} for c in checks]
        result=endpoint_geometry(nav,positions,MeasuredFixture())
        self.assertTrue(result['initial_slots_clear'])
        self.assertEqual(result['clear_arrival_candidate_count'],0)
        self.assertEqual(len(result['arrival_heading_candidates']),24)
        self.assertEqual(result['clearance_m'],1.45)
        self.assertFalse(result['global_impossibility_proven'])

    def test_failed_draft_restores_points_but_never_a_pass_certificate(self):
        with tempfile.TemporaryDirectory() as d:
            store = SelectionStore(d)
            session = store.create({'scene_id': 'citysample'})
            result, _ = selection_fixture()
            result.update(session_id=session['id'], state='editing')
            result['preflight']['pass'] = False
            write_json(store.directory(session['id'])/'ue-result.json', result)
            ref = store.checkpoint_draft(session['id'])
            store.update(session['id'], status='cancelled')
            restored = store.create({'scene_id': 'citysample', 'source_draft_ref': ref})
            request = json.loads(prepare_ue_request(store, restored).read_text())
            self.assertEqual(request['initial_selection']['spawn'], result['spawn'])
            restored_landmark = dict(request['initial_selection']['landmark'])
            self.assertEqual(restored_landmark.pop('name_en'), 'selected surface region')
            self.assertEqual(restored_landmark, result['landmark'])
            self.assertEqual(request['initial_selection']['approach'], result['approach'])
            self.assertEqual(request['initial_selection']['state'], 'editing')
            self.assertNotIn('preflight', request['initial_selection'])
            self.assertFalse(store.list_saved())
            with self.assertRaises((OSError, ValueError)):
                store.load_draft(dict(ref, sha256='0'*64))
            self.assertFalse((store.directory(session['id'])/'selection.json').exists())

    def test_binary_manifest_detects_stale_source_and_binary(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            source = p/'Source/module.cpp'
            source.parent.mkdir(); source.write_text('test source')
            binary = p/'Binaries/Linux/libUnrealEditor-ManualSceneSelection.so'
            binary.parent.mkdir(parents=True); binary.write_bytes(b'test binary')
            manifest = p/'build/build-manifest.json'; manifest.parent.mkdir()
            with self.assertRaises(ValueError): verify_plugin(p)
            manifest.write_text(json.dumps({'schema': 'manual-selection-build-v1',
                'sources': source_hashes(p), 'binary_sha256': file_hash(binary)}))
            verify_plugin(p)
            source.write_text('changed source')
            with self.assertRaises(ValueError): verify_plugin(p)
            source.write_text('test source'); binary.write_bytes(b'changed binary')
            with self.assertRaises(ValueError): verify_plugin(p)

    def test_compiled_support_policy_keeps_landmark_identity_and_geometry_strict(self):
        header = Path(__file__).resolve().parents[2]/'ue/ManualSceneSelection/Source/ManualSceneSelection/Private/SelectionIdentityPolicy.h'
        with tempfile.TemporaryDirectory() as d:
            source = Path(d)/'policy.cpp'
            source.write_text('#include "'+str(header)+'"\n#include <cassert>\nint main(){\n'+r'''
                assert(SelectionReferencePass(true,true,false,0.000001,true,true,-1,-1,0));
                assert(!SelectionReferencePass(true,true,false,0.000001,false,true,-1,-1,0));
                assert(!SelectionReferencePass(true,false,false,0.000001,true,true,-1,-1,0));
                assert(!SelectionReferencePass(true,true,false,.051,true,true,-1,-1,0));
                assert(!SelectionReferencePass(true,true,false,0,true,false,-1,-1,0));
                assert(!SelectionReferencePass(true,true,true,0,true,true,-1,-.8,.2));
                assert(!SelectionReferencePass(false,true,true,0,true,true,-1,-1,0));
                assert(!SelectionReferencePass(true,true,true,NAN,true,true,-1,-1,0));
                assert(SelectionReferencePass(true,true,true,0,false,false,0,0,0));
            }''')
            executable = Path(d)/'policy'
            subprocess.run(['g++','-std=c++17',str(source),'-o',str(executable)],check=True)
            subprocess.run([str(executable)],check=True)
