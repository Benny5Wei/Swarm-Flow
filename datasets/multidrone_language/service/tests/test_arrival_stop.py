import copy
import unittest
from test_automatic_altitude import request, observations, camera_offsets
from planner import compile_plan, InputError
from automatic_altitude import resolve, require_resolved
from landmark_arrival import LandmarkArrival
from single_target_task import arrival_terminal_report


class ArrivalStopTests(unittest.TestCase):
    def task(self,key='junction_mailboxes',formation='V形',suffix='停止'):
        r=request(key,formation)
        r['instruction']=r['instruction'].replace('悬停3秒，结束任务。',suffix)
        return r

    def test_stop_matrix_preserves_label_goal_and_no_dwell(self):
        for key,formation in [('junction_mailboxes','V形'),('junction_tree','三角')]:
            for suffix in ('停止','停止。','到达后停止','然后停止','停止，结束任务。','结束任务。','到达后停止，结束任务。'):
                req=self.task(key,formation,suffix);before=copy.deepcopy(req);p=compile_plan(req)
                self.assertEqual(req,before)
                self.assertEqual(p['request']['instruction'],req['instruction'])
                self.assertTrue(p['instruction_resolution']['arrival_stop'])
                self.assertTrue(all(x['hold_s']==0 for x in p['phases']))
                self.assertNotIn('arrival_hold',[x['single_target_role'] for x in p['phases']])
                self.assertNotIn('悬停',p['instruction_resolution']['numeric_instruction'])
                self.assertNotIn('land',[x['kind'] for x in p['phases']])
                c=p['terminal_contract'];self.assertFalse(c['return_to_spawn'])
                self.assertEqual(c['completion_cleanup'],'paused_simulation_keep_control')
                self.assertEqual(c['arrival_gate_phase_index'],len(p['phases'])-1)
                self.assertEqual(c['camera_verification_phase_index'],len(p['phases'])-1)
                self.assertEqual(c['stop_confirmation_s'],.25)
                LandmarkArrival(p)

    def test_automatic_height_recompile_keeps_stop_contract(self):
        req=self.task();p=resolve(compile_plan(req),*observations(req),{},camera_offsets=camera_offsets(req))
        require_resolved(p)
        self.assertEqual(p['instruction_resolution']['hold_s'],0.)
        self.assertTrue(all(x['hold_s']==0 for x in p['phases']))
        self.assertEqual(p['request']['instruction'],req['instruction'])

    def test_existing_explicit_hold_preserved(self):
        p=compile_plan(request());self.assertNotIn('arrival_stop',p['instruction_resolution'])
        self.assertEqual(p['phases'][p['instruction_resolution']['arrival_hover_phase_index']]['hold_s'],3.)
        self.assertEqual(len([x for x in p['phases'] if x['single_target_role']=='arrival_hold']),1)

    def test_stop_requires_all_fleet_and_actual_deceleration(self):
        p=compile_plan(self.task());targets=p['phases'][-1]['targets'];audit=LandmarkArrival(p)
        speeds={n:0. for n in targets}; stamps={n:1000000000 for n in targets}
        self.assertFalse(audit.report()['pass'])
        for t in range(7):
            stamps={n:1000000000+t*50000000 for n in targets}
            self.assertTrue(audit.observe(audit.phase,t*.05,targets,speeds,stamps))
        self.assertTrue(audit.report()['pass'])
        args=dict(paused=True,camera_verified=True,completed=True)
        self.assertTrue(arrival_terminal_report(p,targets,speeds,stamps,**args)['pass'])
        speeds[next(iter(speeds))]=.3
        self.assertFalse(arrival_terminal_report(p,targets,speeds,stamps,**args)['pass'])
        speeds={n:0. for n in targets}
        missing=copy.deepcopy(targets);missing.pop(next(iter(missing)))
        self.assertFalse(arrival_terminal_report(p,missing,speeds,stamps,**args)['pass'])
        wrong={n:[v[0]+1.,v[1],v[2]] for n,v in targets.items()}
        self.assertFalse(arrival_terminal_report(p,wrong,speeds,stamps,**args)['pass'])

    def test_stop_does_not_ignore_unknown_actions(self):
        for suffix in ('拍照后停止','拍照后停止，结束任务。','停止，然后返回出生点',
                       '停止，然后落地','停止，再飞到路口圆柱广告牌前方，停止',
                       '停止，拍照','停',''):
            with self.subTest(suffix=suffix):
                with self.assertRaises(InputError):compile_plan(self.task(suffix=suffix))

    def test_standalone_stop_equals_legacy_execution_without_rewriting_label(self):
        req=self.task(); plan=compile_plan(req)
        legacy=compile_plan(self.task(suffix='停止，结束任务。'))
        self.assertEqual(plan['phases'],legacy['phases'])
        self.assertEqual(plan['terminal_contract'],legacy['terminal_contract'])
        self.assertEqual(plan['request']['instruction'],req['instruction'])
        self.assertNotIn('结束任务',plan['request']['instruction'])
        self.assertEqual(plan['instruction_resolution']['original_instruction'],req['instruction'])

    def test_eight_registered_targets_with_stop_only(self):
        import json
        from test_automatic_altitude import DATA
        cases=[('junction_mailboxes','V形','路口蓝色邮箱组前方'),
               ('junction_tree','三角','广场圆形树池前方'),
               ('junction_advert','V形','路口圆柱广告牌前方'),
               ('hub_bench','三角','空地上的独立灰色长椅前方'),
               ('hub_mailbox','V形','邮箱前方'),
               ('hub_newsstand','V形','圆顶报刊亭前方'),
               ('hub_bus','V形','公交候车亭前方'),
               ('hub_van','V形','空地静态面包车前方')]
        for key,formation,target in cases:
            with self.subTest(target=target):
                req=json.loads((DATA/'system/all_landmarks_regression_20261106'/f'{key}.request.json').read_text())
                req['instruction']=f'{formation}编队起飞，飞到{target}，停止'
                before=copy.deepcopy(req); plan=compile_plan(req)
                self.assertEqual(req,before)
                self.assertEqual(plan['request']['instruction'],req['instruction'])
                self.assertTrue(plan['instruction_resolution']['arrival_stop'])
                self.assertFalse(plan['terminal_contract']['return_to_spawn'])
                self.assertEqual(plan['terminal_contract']['completion_trigger'],'complete_fleet_centroid_arrived_and_stopped')
                self.assertEqual(plan['instruction_resolution']['automatic_altitude']['status'],'pending_live_resolution')
                self.assertTrue(all(p['hold_s']==0 and p['kind']!='land' for p in plan['phases']))
                LandmarkArrival(plan)

if __name__=='__main__':unittest.main()
