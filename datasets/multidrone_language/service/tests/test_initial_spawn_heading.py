"""Initial body yaw must agree with the prearm camera, including westbound tasks."""
import copy
import math
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from runtime import settings_for
from planner import compile_plan
from initial_visibility import validate_policy
from test_single_target_phase import task

class InitialSpawnHeading(unittest.TestCase):
    def test_westbound_body_matches_plan_without_changing_spawn(self):
        request=task(target='邮箱附近',formation='一字')
        plan=compile_plan(request)
        angles=validate_policy(plan)['headings_degrees']
        # Settings must preserve a westbound tangent instead of falling back to map yaw.
        angles={name:-170.61848983925177 for name in angles}
        before=copy.deepcopy(request)
        settings=settings_for(request,initial_headings=angles)
        self.assertEqual(request,before)
        for pose in request['spawn_positions_ned_m']:
            vehicle=settings['Vehicles'][pose['vehicle_name']]
            self.assertEqual(vehicle['Yaw'],angles[pose['vehicle_name']])
            self.assertEqual([vehicle[k] for k in ('X','Y','Z')],[pose[k] for k in ('x','y','z')])

    def test_partial_or_invalid_headings_rejected(self):
        request=task(target='邮箱附近',formation='一字')
        names=[p['vehicle_name'] for p in request['spawn_positions_ned_m']]
        with self.assertRaises(ValueError):settings_for(request,initial_headings={})
        for value in (math.nan,math.inf,True,'90'):
            with self.assertRaises(ValueError):settings_for(request,initial_headings=dict.fromkeys(names,value))

if __name__=='__main__':unittest.main()
