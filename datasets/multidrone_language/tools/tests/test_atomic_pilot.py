import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from test_auto_collect import ac, MemoryAPI
from server import App, Store
from atomic_pilot import PilotAudit
from manual_selection import SelectionStore


class PilotAPI(MemoryAPI):
    def get(self,path):
        value = super().get(path)
        if path == '/api/health':
            from runtime import COLLECTOR_VERSION
            value['collector_version'] = getattr(self, 'collector_version', COLLECTOR_VERSION)
        return value


class PilotTests(unittest.TestCase):
    def setUp(self):
        self.specs = ac.load_json(ac.DATASET/'config/pilot_specs.example.json')
        self.manifest = ac.prepare_pilot(self.specs)
        self.out = tempfile.TemporaryDirectory()
        self.addCleanup(self.out.cleanup)
        self.app = SimpleNamespace(selections=SelectionStore(Path(self.out.name)))

    def plan(self,s,**extra):
        return App.compile(self.app, {'atomic_spec':s,'safety_confirmed':True,**extra})

    def test_service_preview_and_store(self):
        store = Store(Path(self.out.name))
        for s,item in zip(self.specs,self.manifest['items']):
            plan = self.plan(s)
            self.assertEqual(ac.digest(plan),item['compiled_plan_sha256'])
            self.assertEqual(App.compile(self.app, plan['request']),plan)
            ident,directory = store.create(plan)
            label = ac.load_json(directory/'instruction.json')['instruction']
            self.assertTrue(label.isascii() and label[0].isalpha())
            self.assertEqual(label, plan['request']['instruction'])
            self.assertEqual(store.get(ident)[1]['collection_type'],item['collection_type'])

    def test_collector_version_pin_is_exact_for_health_and_qa(self):
        from runtime import COLLECTOR_VERSION
        self.assertEqual(ac.pilot.COLLECTOR, COLLECTOR_VERSION)
        api = PilotAPI()
        request = self.plan(self.specs[0])['request']
        entry = {'quality': {'pass': True, 'checks': dict.fromkeys(ac.required_checks(request), True)}}
        for version in (68, COLLECTOR_VERSION, COLLECTOR_VERSION + 1):
            with self.subTest(version=version):
                api.collector_version = version
                api.compile = lambda raw: App.compile(self.app, raw)
                if version != COLLECTOR_VERSION:
                    result = ac.BatchRunner(self.manifest, api, Path(self.out.name)/str(version)).run()
                    self.assertEqual(result['status'], 'halted')
                    self.assertEqual(api.submissions, 0)
                entry['quality']['collector_version'] = version
                self.assertEqual(ac.checked_quality(entry, request, test_mode=True)[0], version == COLLECTOR_VERSION)

    def test_frozen_scene_prevents_planning_even_if_reported_available(self):
        api = PilotAPI()
        get = api.get
        api.get = lambda path: ([dict(id='citysample', available=True, frozen=True)]
                                if path == '/api/scenes' else get(path))
        result = ac.BatchRunner(self.manifest, api, Path(self.out.name)/'frozen').run()
        self.assertEqual(result['status'], 'halted')
        self.assertIn('冻结', result['stop_reason'])
        self.assertFalse(any(method == 'POST' for method, _ in api.calls))

    def test_reject_wrong_semantics(self):
        for extra in ({'collection_type':'type1'},{'selection_ref':{}},{'instruction':'bad'}):
            with self.assertRaises(ValueError): self.plan(self.specs[1],**extra)
        for changes in ({'template_id':'SFAT-E02-default'}, {'template_id':'SFAT-M03-left'},
                        {'parameters':{'spacing_m':2.5}}, {'formation':'diamond'},
                        {'drone_count':2}, {'template_id':'SFAT-F02-lateral_line-column'}):
            with self.assertRaises(ValueError): self.plan({**self.specs[1],**changes})
        self.manifest['items'][0]['compiled_plan_sha256'] = '0'*64
        with self.assertRaises(ac.BatchError): ac.validate_manifest(self.manifest)

    def test_type1_axes_and_terminals(self):
        for template,params,delta in [('M02-forward',{'distance_m':3},[0,3,0]),
                ('M04-default',{'height_change_m':2},[0,0,-2]),('M05-default',{'height_change_m':2},[0,0,2])]:
            plan = self.plan({**self.specs[0], 'template_id':'SFAT-'+template,'heading_degrees':90,'parameters':params})
            self.assertEqual(len(plan['phases']),1)
            self.assertEqual(plan['terminal_mode'],'airborne_hold')
            for row in plan['request']['spawn_positions_ned_m']:
                for goal,k,v in zip(plan['phases'][0]['targets'][row['vehicle_name']],('x','y','z'),delta):
                    self.assertAlmostEqual(goal-row[k],v)

    def test_path_evidence(self):
        for s in self.specs:
            plan = self.plan(s)
            for inject in (False, True):
                audit = PilotAudit(plan)
                targets = plan['phases'][0]['targets']
                start = dict(zip(targets,audit.first))
                for tick in range(151):
                    f = min(tick/25,1.)
                    pts = {n:[a+(b-a)*f for a,b in zip(start[n],g)] for n,g in targets.items()}
                    if inject and tick == 20: pts['Drone1'][2] += 1
                    audit.observe(tick*20_000_000,pts,dict.fromkeys(pts,0.))
                self.assertEqual(audit.report()['pass'],not inject)

    def test_catalog_shapes_match_executable_slots(self):
        catalog = ac.pilot.catalog()
        for row in catalog['items']:
            for shape in row['formations']:
                for n, slots in catalog['formation_info'][shape]['slots'].items():
                    with self.subTest(template=row['template_id'],formation=shape,n=n):
                        spec = {**self.specs[0], 'template_id':row['template_id'], 'drone_count':n,
                                'size_regime':'standard' if n<=6 else 'scale_test',
                                'formation':shape, 'center_world_ned_m':[10,20,-8], 'heading_degrees':0,
                                'parameters':{k:v[0] for k,v in row['parameters'].items()}}
                        plan = self.plan(spec)
                        self.assertEqual(len(plan['phases']),1)
                        self.assertEqual(plan['request']['instruction'],row['instruction'].format(**spec['parameters']))
                        self.assertTrue(plan['request']['instruction'].isascii())
                        for drone,slot in zip(plan['request']['spawn_positions_ned_m'],slots):
                            self.assertEqual([drone[k] for k in 'xyz'],[a+b for a,b in zip([10,20,-8],slot)])
        with self.assertRaises(ValueError): self.plan({**self.specs[0],'formation':'triangle','drone_count':4})
        with self.assertRaises(ValueError): self.plan({**self.specs[0],'drone_count':7})
        with self.assertRaises(ValueError): self.plan({**self.specs[0],'drone_count':6,'size_regime':'scale_test'})

    def test_non_linear_geometry_and_slot_identity(self):
        # Rows/columns for a grid, a closed perimeter for diamonds/rings, both wings for V.
        cases = {
            ('grid', 4): {(0, 1), (2, 3), (0, 2), (1, 3)},
            ('grid', 9): {(0, 1), (1, 2), (3, 4), (4, 5), (6, 7), (7, 8),
                          (0, 3), (1, 4), (2, 5), (3, 6), (4, 7), (5, 8)},
            ('v', 5): {(0, 1), (0, 2), (1, 3), (2, 4)},
        }
        for formation, n in [('diamond', 4), ('diamond', 8), ('circle', 7), ('circle', 10)]:
            cases[formation, n] = {(i, (i+1) % n) for i in range(n)}
        for (shape, n), edges in cases.items():
            with self.subTest(shape=shape, n=n):
                spec = {**self.specs[0], 'template_id':'SFAT-M02-right', 'formation':shape,
                        'drone_count':n, 'size_regime':'scale_test' if n >= 7 else 'standard',
                        'parameters':{'distance_m':2}, 'center_world_ned_m':[10, 20, -8],
                        'heading_degrees':90}
                plan = self.plan(spec)
                self.assertEqual(len(plan['phases']), 1)
                contract = plan['atomic_contract']
                self.assertEqual(set(map(tuple, contract['neighbor_edges'])), edges)
                template = contract['formation_template']
                self.assertEqual(template['id'], f'{shape}_n{n}_v1')
                slots = template['slot_offsets_m']
                self.assertTrue(all(abs(sum(axis)) < 1e-8 for axis in zip(*slots)))
                for i, j in edges:
                    self.assertAlmostEqual(math.dist(slots[i], slots[j]), math.sqrt(18) if shape == 'v' else 3.)
                self.assertEqual(contract['slot_order'], [f'Drone{i+1}' for i in range(n)])
                for i, (forward, right, down) in enumerate(slots):
                    name = contract['slot_order'][i]
                    row = plan['request']['spawn_positions_ned_m'][i]
                    self.assertEqual(row['vehicle_name'], name)
                    self.assertEqual(plan['request']['initial_state']['slot_assignment'][name], i)
                    self.assertLess(math.dist([row[k] for k in 'xyz'], [10-right, 20+forward, -8+down]), 1e-8)
                    self.assertLess(math.dist(plan['phases'][0]['targets'][name], [8-right, 20+forward, -8+down]), 1e-8)
                if shape == 'grid':
                    self.assertGreater(slots[0][0], 0.)
                    self.assertLess(slots[0][1], 0.)
                elif shape == 'diamond':
                    self.assertGreater(slots[0][0], 0.)
                    self.assertEqual(slots[0][1], 0.)
                elif shape == 'circle':
                    radius = 3 / (2*math.sin(math.pi/n))
                    self.assertTrue(all(abs(math.hypot(*p)-radius) < 1e-8 for p in slots))

    def test_registered_pilot_streams_bound_region_and_reuses_it_for_small_actions(self):
        from unittest.mock import patch
        from capture_streaming import atomic_region, prepare
        import json
        ref = {'id':'SEL_'+'4'*16,'revision':4,'sha256':'b'*64}
        s = {**self.specs[0],'formation':'grid','drone_count':4,'spawn_ref':ref}
        snap = {'request':{'scene_id':s['scene_id'],'initial_state':{
            'center_world_ned_m':s['center_world_ned_m'],'heading_degrees':s['heading_degrees']}}}
        with patch.object(SelectionStore, 'load_snapshot', return_value=snap):
            req = self.plan(s)['request']
            area = atomic_region(self.out.name,req)
            self.assertEqual(area, {'spawn_ref':ref,'center_world_ned_m':s['center_world_ned_m'],'radius_m':75.})
            for distance in (2,100):
                plan = self.plan({**s,'template_id':'SFAT-M02-right','parameters':{'distance_m':distance}})
                envelope = atomic_region(self.out.name,plan['request'])
                for p in plan['phases'][0]['targets'].values():
                    self.assertLessEqual(math.dist(p,s['center_world_ned_m'])+60, envelope['radius_m'])
                self.assertEqual(envelope == area, distance == 2)
            with patch('selection_plugin.verify_plugin'):
                record = prepare(self.out.name,req,self.out.name,'/tmp/project.uproject',atomic_area=area)
            self.assertEqual(json.loads(record.read_text())['spawn_ref'],ref)
            self.assertIsNone(atomic_region(self.out.name,self.plan(self.specs[0])['request']))

    def test_non_linear_population_and_task_limits(self):
        for shape, n in [('grid', 5), ('grid', 8), ('diamond', 3), ('diamond', 9), ('circle', 6)]:
            with self.subTest(shape=shape, n=n), self.assertRaises(ValueError):
                self.plan({**self.specs[0], 'formation':shape, 'drone_count':n,
                           'size_regime':'scale_test' if n >= 7 else 'standard'})
        for spec in self.specs[1:]:
            for shape in ('v','grid','diamond','circle'):
                n = 7 if shape == 'circle' else (5 if shape == 'v' else 4)
                with self.subTest(shape=shape, template=spec['template_id']), self.assertRaises(ValueError):
                    self.plan({**spec, 'formation':shape, 'drone_count':n,
                               'size_regime':'scale_test' if n >= 7 else 'standard'})

    def test_runner_resume_without_duplicate_submit(self):
        api = PilotAPI(); api.compile = lambda raw:App.compile(self.app,raw)
        def evidence(row):
            row['quality'] = {'pass':True,'collector_version':ac.pilot.COLLECTOR,
                              'checks':dict.fromkeys(ac.required_checks(row['request']), True)}
        api.entry_transform = evidence
        for lost in (True,False):
            api.lost_response = lost
            directory = Path(self.out.name)/str(lost)
            def run(resume=False):
                return ac.BatchRunner(self.manifest, api, directory,resume=resume).run()
            result = run(); count = api.submissions
            self.assertEqual(result['status'],'halted' if lost else 'completed_pending_review')
            self.assertEqual(run(True)['status'],result['status'])
            self.assertEqual(api.submissions,count)
