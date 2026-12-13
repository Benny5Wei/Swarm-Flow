"""Ground rejection keeps per-vehicle evidence and never changes flight goals."""
from pathlib import Path
from types import SimpleNamespace as NS
import sys, unittest, json, copy
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from ground_calibration import assess_ground

def state(position=(0,0,0),velocity=(0,0,0)):
    vector=lambda p:NS(**dict(zip(('x_val','y_val','z_val'),p)))
    return NS(kinematics_estimated=NS(position=vector(position),linear_velocity=vector(velocity)))

class GroundTests(unittest.TestCase):
    def test_latest_five_failure_names_actual_height_difference(self):
        origins={f'Drone{i+1}':[-102.,-12.+3*i,4.5] for i in range(5)}
        states={n:state((0,0,.596611738204956 if n!='Drone5' else 0)) for n in origins}
        before=copy.deepcopy(origins);r=assess_ground(states,origins)
        self.assertFalse(r['pass']);self.assertAlmostEqual(r['height_spread_m'],.596611738204956)
        self.assertIn('Drone5',r['errors'][0]);self.assertIn('0.597',r['errors'][0])
        self.assertEqual(len(r['vehicles']),5);self.assertEqual(origins,before)
        self.assertFalse(r['spawn_or_goal_changed']);json.dumps(r,allow_nan=False)
    def test_one_to_ten_flat_ground_preserves_all_heights(self):
        for count in range(1,11):
            origins={f'Drone{i+1}':[0.,3.*i,-.3] for i in range(count)}
            r=assess_ground({n:state((0,0,.3)) for n in origins},origins)
            self.assertTrue(r['pass']);self.assertEqual(r['ground_world_ned_m'],dict.fromkeys(origins,0.))
    def test_original_thresholds_not_relaxed(self):
        origins={'a':[0,0,0],'b':[0,3,0]}
        for z,passed in ((.5,True),(.500001,False)):
            self.assertEqual(assess_ground({'a':state(),'b':state((0,0,z))},origins)['pass'],passed)
        for p,v in [((.500001,0,0),(0,0,0)),((0,0,3.000001),(0,0,0)),((0,0,0),(.080001,0,0))]:
            self.assertFalse(assess_ground({'a':state(p,v)},{'a':[0,0,0]})['pass'])
    def test_nonfinite_measurements_fail_with_valid_json_evidence(self):
        for bad in (float('nan'),float('inf'),-float('inf')):
            for s in (state((bad,0,0)),state(velocity=(bad,0,0))):
                r=assess_ground({'a':s},{'a':[0,0,0]})
                self.assertFalse(r['pass']);self.assertIn('禁止解锁',r['errors'][0]);json.dumps(r,allow_nan=False)
    def test_empty_team_never_passes(self):
        self.assertFalse(assess_ground({}, {})['pass'])


class GroundCollectorTests(unittest.TestCase):
    def test_five_drone_ground_failure_saves_evidence_before_arming(self):
        import tempfile,threading
        from unittest.mock import Mock,patch
        from test_avoidance import request,state as air_state
        from planner import compile_plan
        from runtime import Collector,settings_for
        req=request(5,True)
        for i,p in enumerate(req['spawn_positions_ned_m']):p.update(x=-102.,y=-12.+3*i,z=4.5)
        plan=compile_plan(req);before=copy.deepcopy(plan)
        c=Mock()
        def read_state(vehicle_name):
            s=air_state();s.kinematics_estimated.position.z_val=.596611738204956 if vehicle_name!='Drone5' else 0.
            return s
        c.getMultirotorState.side_effect=read_state
        manager=Mock();manager.ensure.return_value=settings_for(plan['request']);manager.status.return_value={'status':'ready'}
        with tempfile.TemporaryDirectory() as tmp,patch('runtime.client',return_value=c):
            collector=Collector(manager,tmp,plan,Mock(),Mock(),threading.Event());report=collector.run()
            evidence=json.loads((Path(tmp)/'config/ground-calibration-report.json').read_text())
            self.assertFalse(evidence['pass']);self.assertEqual(len(evidence['vehicles']),5)
            self.assertTrue(any(e['name']=='ground_calibration_failed' for e in collector.events))
            self.assertFalse((Path(tmp)/'config/resolved-execution-plan.json').exists())
        self.assertIn('Drone5',report['error']);self.assertFalse(report['pass']);self.assertEqual(plan,before)
        c.simSetTimeOfDay.assert_called_once_with(True,'2026-06-21 12:00:00',False,0.0,0.1,True)
        self.assertFalse(any(call.args and call.args[0] is True for call in c.armDisarm.call_args_list))
        c.moveByVelocityAsync.assert_not_called()

if __name__=='__main__':unittest.main()
