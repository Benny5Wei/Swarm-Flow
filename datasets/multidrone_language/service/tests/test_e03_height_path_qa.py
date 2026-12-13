"""Offline tests: 0.50 m is a path residual limit, not a new position/safety tolerance."""
import copy
import csv
import math
import tempfile
import unittest
from pathlib import Path

from site_landmark_audit import consistent_landmark_report, height_adjusted_pass
from test_site_landmark import bound, sample
from type2_fixtures import replay
from console_portal import automation  # exposes project tools as normal executable modules
from recheck_e03_height import replay as replay_csv


def offset(vec, delta, phase=0, who=None, when=lambda t:.3<t<.7):
    return lambda i,t,n,p: [x+delta*v for x,v in zip(p,vec)] if i==phase and (who is None or n==who) and when(t) else p


def origins(plan):
    return [[r[k] for k in 'xyz'] for r in plan['request']['spawn_positions_ned_m']]


class HeightPathQA(unittest.TestCase):
    def test_boundary_inclusive_and_limited_to_real_adjustments(self):
        for z,ground in ((-1,6),(7,11)):
            site=sample(z,ground); site['heading_degrees']=90.  # First leg has no world-Y component.
            plan=bound(site,'E03'); self.assertTrue(height_adjusted_pass(plan,origins(plan)))
            for error,want in ((.49,True),(.50,True),(.501,False)):
                with self.subTest(z=z,error=error):
                    r=replay(plan,offset([0,1,0],error)); self.assertIs(r['pass'],want,r)
                    self.assertEqual(r['path_qa']['limits_m'],[.5,.25]);self.assertAlmostEqual(r['path_qa']['max_errors_m'][0],error)
        plan=bound(sample(),'E03'); f=plan['atomic_contract']['site_landmark']['forward']; r=replay(plan,offset(f,.35))
        self.assertNotIn('path_qa',r); self.assertFalse(r['pass']); self.assertIn('path_slots_or_reversal',r['errors'])
        plan=bound(sample(-1,6),'E03');plan['atomic_contract']['site_landmark']['height_alignment']['shift_ned_z_m']*=-1
        self.assertFalse(height_adjusted_pass(plan,origins(plan)))

    def test_pass_leg_turnaround_spacing_and_stop_remain_strict(self):
        plan=bound(sample(-1,6),'E03'); c=plan['atomic_contract']['site_landmark']; goals=plan['phases'][0]['targets']; starts=origins(plan)
        for transform,reason in ((offset(c['right'],.35,1), 'path_slots_or_reversal'),
             (offset(c['forward'],.35,when=lambda t:t==1),'phase_discontinuity')):
            r=replay(plan,transform); self.assertFalse(r['pass']); self.assertIn(reason,r['errors'])
        d=[a-b for a,b in zip(goals['Drone1'],starts[0])]; unit=[v/math.hypot(*d) for v in d]
        r=replay(plan,offset(unit,-.45));self.assertIn('path_slots_or_reversal',r['errors']);self.assertLess(r['max_path_error_m'],.25)
        edge=[a-b for a,b in zip(starts[0],starts[1])];r=replay(plan,offset([x/math.hypot(*edge) for x in edge],.35,who='Drone1'))
        self.assertIn('formation_spacing',r['errors']);self.assertFalse(replay(plan,stop=False)['pass'])

    def test_other_type2_tasks_keep_the_old_path_tolerance(self):
        for task in ('E01','E02'):
            plan=bound(sample(),task); start=origins(plan)[0]; end=plan['phases'][0]['targets']['Drone1']; x,y=end[0]-start[0],end[1]-start[1]
            norm=math.hypot(x,y); r=replay(plan,offset([-y/norm,x/norm,0],.35))
            self.assertNotIn('path_qa',r); self.assertIn('path_slots_or_reversal',r['errors'])

    def test_report_cannot_move_the_tolerance_to_the_pass_leg_or_discard_version(self):
        plan=bound(sample(-1,6),'E03'); c=plan['atomic_contract']['site_landmark']; req=plan['request']; names=plan['atomic_contract']['slot_order']
        r=replay(plan,offset(c['forward'],.4));self.assertTrue(r['pass']); summary=dict(task_id='E03',case_id=req['atomic_spec']['case_id'],
            measured_all_views=True,views_conclusive=True,visible_members=names,trajectory=r)
        q={'site_type2':summary,'checks':dict.fromkeys(('site_landmark_identity_verified','site_precontrol_corridor_verified',
            'site_landmark_initial_view_verified','site_landmark_task_verified','pilot_task_semantics_verified'), True)}
        self.assertTrue(consistent_landmark_report(q,req)); policy=r.pop('path_qa');self.assertFalse(consistent_landmark_report(q,req))
        for edit in ({'limits_m':[.5,.5]},{'policy':'unknown'},{'max_errors_m':[.4,.3]},{'max_errors_m':[.51,.1]},{'max_errors_m':[True,0]}):
            r['path_qa']={**policy,**edit};self.assertFalse(consistent_landmark_report(q,req))

    def test_replay_refuses_missing_group_phase_and_truncated_window(self):
        plan=bound(sample(-1,6),'E03'); names=plan['atomic_contract']['slot_order']; st=origins(plan); t0=1_000_000_000; t1=t0+20_000_000
        rows=[[t,n,*p,0,0,0,0] for t in (t0,t1) for n,p in zip(names,st)]
        win={'completed':True,'execution_passed':True,'atomic_start_timestamp_ns':t0,'atomic_end_timestamp_ns':t1}; rgb={'origin_timestamp_ns':t0,'end_timestamp_ns':t1,'control_samples':2}
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp)/'states.csv'
            def run(record):
                with f.open('w',newline='') as out:
                    w=csv.writer(out);w.writerow('simulation_timestamp_ns drone_id x_ned_m y_ned_m z_ned_m vx_mps vy_mps vz_mps phase'.split());w.writerows(record)
                return replay_csv(f,plan,win,rgb)
            old,new=run(rows);self.assertEqual(old['samples'],2);self.assertNotIn('path_qa',old);self.assertIn('path_qa',new)
            for bad in (rows[:-1],rows[:len(names)],rows[len(names):],rows[::-1]):
                with self.assertRaises(ValueError):run(bad)
            bad=copy.deepcopy(rows);bad[-1][-1]=1
            with self.assertRaises(ValueError):run(bad)
